// OpenMP-parallel C++17 Global Algebraic Structure Solver for Santa 2026 (Solver #8: cpp_struct_dag).
// Combines 3 specialized structural synthesis engines + exact internal self-verifier + SSA CSE/DCE:
//   Engine A: Global Multiplicative Exponent-Vector CSE (Pippenger Pair Contraction) + Factor DAG
//   Engine B: Difference-GCD Affine + Continued-Fraction Rational + 3-Target Linear Arborescence
//   Engine C: Hybrid Structure-Seeded 45-Pool + 3-Scratch R1/R2/R3 + Pollard's Rho Growing Pool
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/struct_dag_solver.cpp -o bin/struct_dag_solver.exe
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
#include <functional>
#include <iostream>
#include <limits>
#include <map>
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

static inline bool eval_op_safe(uint8_t op, i64 a, i64 b, i64 vl, i64& out) {
    i128 res = 0;
    if (op == OP_ADD) {
        res = static_cast<i128>(a) + static_cast<i128>(b);
    } else if (op == OP_SUB) {
        if (a <= b) return false;
        res = static_cast<i128>(a) - static_cast<i128>(b);
    } else if (op == OP_MUL) {
        res = static_cast<i128>(a) * static_cast<i128>(b);
    } else {
        if (b <= 0 || (a % b) != 0) return false;
        res = static_cast<i128>(a / b);
    }
    if (res < 1 || res > static_cast<i128>(vl)) return false;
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
            u64 r = 1, q = M.one, g = 1, x = y, ys = y;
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
        u64 r = 1, q = 1, g = 1, x = y, ys = y;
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
                u64 d = pollard_brent(cur, remaining_budget);
                if (d == cur || d <= 1) {
                    all_prime = false;
                    remaining_budget = 0;
                    raw_factors.push_back(cur);
                } else {
                    remaining_budget = std::max(0, remaining_budget - std::min(remaining_budget, 1500));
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
};

static FactorCache& get_thread_factor_cache() {
    static thread_local FactorCache fc;
    return fc;
}

static void enumerate_divisors_from_pp_into(u64 n, const PrimePowerList& pp,
                                            std::vector<i64>& out, std::vector<u64>& divs,
                                            size_t max_divs = 200) {
    out.clear();
    if (n <= 1 || pp.empty()) return;
    const u64 sq = exact_uisqrt(n);
    divs.clear();
    divs.push_back(1ULL);
    const size_t INTERMEDIATE_CAP = 1536;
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
                if (prod <= static_cast<u128>(n)) divs.push_back(static_cast<u64>(prod));
            }
        }
        if (divs.size() > INTERMEDIATE_CAP) {
            std::sort(divs.begin(), divs.end());
            divs.erase(std::unique(divs.begin(), divs.end()), divs.end());
            if (divs.size() > INTERMEDIATE_CAP) {
                std::vector<u64> kept;
                kept.reserve(768);
                const size_t Nsz = divs.size();
                for (size_t i = 0; i < std::min<size_t>(200, Nsz); ++i) kept.push_back(divs[i]);
                auto it_sq = std::lower_bound(divs.begin(), divs.end(), sq);
                size_t sq_pos = static_cast<size_t>(it_sq - divs.begin());
                size_t lo = (sq_pos > 128) ? (sq_pos - 128) : 0;
                size_t hi = std::min(Nsz, sq_pos + 128);
                for (size_t i = lo; i < hi; ++i) kept.push_back(divs[i]);
                size_t stride = std::max<size_t>(1, Nsz / 200);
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
        sel.reserve(max_divs + 32);
        const size_t Nsz = divs.size();
        auto it_sq = std::lower_bound(divs.begin(), divs.end(), sq);
        size_t sq_pos = static_cast<size_t>(it_sq - divs.begin());
        size_t sq_lo = (sq_pos > 48) ? (sq_pos - 48) : 0;
        size_t sq_hi = std::min(Nsz, sq_pos + 36);
        for (size_t i = sq_lo; i < sq_hi; ++i) sel.push_back(divs[i]);
        for (size_t i = 0; i < std::min<size_t>(48, Nsz); ++i) sel.push_back(divs[i]);
        std::sort(sel.begin(), sel.end());
        sel.erase(std::unique(sel.begin(), sel.end()), sel.end());
        if (sel.size() < max_divs) {
            size_t need = max_divs - sel.size();
            size_t stride = std::max<size_t>(1, Nsz / (need + 1));
            for (size_t i = 0; i < Nsz && sel.size() < max_divs; i += stride) {
                if (!std::binary_search(sel.begin(), sel.end(), divs[i])) sel.push_back(divs[i]);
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
            if (old_keys[i] != 0) insert_or_assign(old_keys[i], old_vals[i]);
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

    V& insert_or_assign(i64 k, const V& v) {
        if ((count + 1) * 2 >= keys.size()) grow();
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(k))) & mask;
        while (true) {
            i64 cur = keys[idx];
            if (cur == 0) {
                keys[idx] = k;
                vals[idx] = v;
                ++count;
                return vals[idx];
            }
            if (cur == k) {
                vals[idx] = v;
                return vals[idx];
            }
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

    inline V* find_mut(i64 k) {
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
    size_t count = 0;
    size_t max_count = 0;
    uint32_t cur_gen = 1;

    void init(size_t cap_pow2 = 262144) {
        keys.assign(cap_pow2, 0);
        gens.assign(cap_pow2, 0);
        mask = cap_pow2 - 1;
        count = 0;
        max_count = (cap_pow2 * 3) / 4;
        cur_gen = 1;
    }

    void clear() {
        ++cur_gen;
        count = 0;
        if (cur_gen == 0) {
            std::fill(gens.begin(), gens.end(), 0);
            cur_gen = 1;
        }
    }

    inline bool insert(i64 k) {
        if (count >= max_count) return false;
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(k))) & mask;
        while (gens[idx] == cur_gen) {
            if (keys[idx] == k) return false;
            idx = (idx + 1) & mask;
        }
        keys[idx] = k;
        gens[idx] = cur_gen;
        ++count;
        return true;
    }
};

struct R2Table {
    static constexpr size_t CAP = 524288;  // 2^19 slots * 16B = 8 MB per thread
    static constexpr size_t MASK = CAP - 1;
    static constexpr size_t MAX_ENTRIES = 196608;
    static constexpr size_t BLOOM_WORDS = 32768;  // 256 KB blocked Bloom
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
    size_t exact_bytes = 2;
    for (size_t step = 0; step < prog.size(); ++step) {
        const Instr& ins = prog[step];
        if (ins.op > 3) return false;
        if (ins.i >= R || ins.j >= R || ins.d >= R) return false;
        if (!defined[ins.i] || !defined[ins.j]) return false;

        const i64 a = regs[ins.i];
        const i64 b = regs[ins.j];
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

// ---------- Verified SSA CSE + Backward Dead-Code Elimination ----------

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
        if (it != uniq_targets.end() && *it == val) return static_cast<int>(it - uniq_targets.begin());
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
        if (!eval_op_safe(ins.op, regs[ins.i], regs[ins.j], p.value_limit, rv)) return prog;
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
    if (verify_program(p, compacted)) return compacted;
    return prog;
}

static std::vector<Instr> optimize_cse_dce(const Puzzle& p, std::vector<Instr> prog) {
    if (prog.size() <= 1) return prog;
    const int R = p.registers;
    if (R <= 0 || R > 64) return prog;

    for (int round = 0; round < 3; ++round) {
        size_t start_sz = prog.size();
        prog = run_dce(p, prog);

        // Live-register value CSE: if step k computes value v that is ALREADY live in reg r_old
        // (and r_old is not overwritten before the next write to ins.d), redirect reads of ins.d
        // to r_old until ins.d is next written, and drop step k (letting DCE clean up).
        const size_t L = prog.size();
        if (L <= 2) break;

        i64 regs[64];
        uint8_t def[64];
        std::memset(regs, 0, sizeof(regs));
        std::memset(def, 0, sizeof(def));
        for (size_t i = 0; i < p.starting_values.size(); ++i) {
            regs[i] = p.starting_values[i];
            def[i] = 1;
        }

        // Precompute next write step for each register after each step k.
        std::vector<std::array<int, 64>> next_write(L + 1);
        next_write[L].fill(static_cast<int>(L));
        for (size_t rk = L; rk > 0; --rk) {
            size_t k = rk - 1;
            next_write[k] = next_write[k + 1];
            next_write[k][prog[k].d] = static_cast<int>(k);
        }

        std::vector<Instr> cand = prog;
        std::vector<uint8_t> drop(L, 0);
        bool any_cse = false;

        for (size_t k = 0; k < L; ++k) {
            if (drop[k]) continue;
            const Instr& ins = cand[k];
            if (!def[ins.i] || !def[ins.j]) break;
            i64 rv = 0;
            if (!eval_op_safe(ins.op, regs[ins.i], regs[ins.j], p.value_limit, rv)) break;

            // Check if rv is already live in some register r_old that survives until ins.d's next write
            int nw_d = next_write[k + 1][ins.d];
            int best_rold = -1;
            for (int r = 0; r < R; ++r) {
                if (def[r] && regs[r] == rv) {
                    if (r == ins.d) {
                        best_rold = r;
                        break;
                    }
                    // Check if r is NOT written before last read of ins.d in (k, nw_d)
                    int last_read_d = -1;
                    for (int t = static_cast<int>(k) + 1; t < nw_d; ++t) {
                        if (!drop[t] && (cand[t].i == ins.d || cand[t].j == ins.d)) last_read_d = t;
                    }
                    if (last_read_d < 0 || next_write[k + 1][r] > last_read_d) {
                        best_rold = r;
                        break;
                    }
                }
            }

            if (best_rold >= 0) {
                if (best_rold != ins.d) {
                    for (int t = static_cast<int>(k) + 1; t < nw_d; ++t) {
                        if (cand[t].i == ins.d) cand[t].i = static_cast<uint8_t>(best_rold);
                        if (cand[t].j == ins.d) cand[t].j = static_cast<uint8_t>(best_rold);
                    }
                }
                drop[k] = 1;
                any_cse = true;
            } else {
                regs[ins.d] = rv;
                def[ins.d] = 1;
            }
        }

        if (any_cse) {
            std::vector<Instr> shrunk;
            shrunk.reserve(L);
            for (size_t k = 0; k < L; ++k) {
                if (!drop[k]) shrunk.push_back(cand[k]);
            }
            if (shrunk.size() < prog.size() && verify_program(p, shrunk)) {
                prog = run_dce(p, shrunk);
            }
        }

        if (prog.size() >= start_sz) break;
    }
    return prog;
}

// ---------- Guaranteed-Valid Fallbacks & Exact Tiny BFS (max_target <= 256, n_targets <= 8) ----------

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
            if (cand.size() < best.size() && verify_program(p, cand)) best = std::move(cand);
        }
    }
    return best;
}

static std::vector<Instr> solve_tiny_bfs(const Puzzle& p, const std::vector<i64>& uncovered) {
    if (uncovered.empty() || uncovered.size() > 8) return {};
    const i64 max_t = uncovered.back();
    if (max_t > 256) return {};
    const int n_sv = static_cast<int>(p.starting_values.size());
    if (p.registers < n_sv + 8) return {};

    // Case 1: exact bitmask BFS for value_limit <= 32, <= 6 uncovered targets.
    if (p.value_limit <= 32 && uncovered.size() <= 6) {
        const int vl = static_cast<int>(p.value_limit);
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
        for (i64 t : uncovered) target_mask |= (1ULL << t);
        if ((init_mask & target_mask) == target_mask) return {};

        struct BfsNode {
            uint64_t mask;
            int32_t parent;
            uint8_t op, va, vb, vd, depth;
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
            for (int v = 1; v <= vl; ++v)
                if ((m >> v) & 1ULL) vals[nv++] = v;

            auto try_add = [&](uint8_t op, int a, int b, int res) -> bool {
                if (res < 1 || res > vl || ((m >> res) & 1ULL)) return false;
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
        for (int32_t cur = goal_idx; cur > 0; cur = q[cur].parent) path.push_back(cur);
        std::reverse(path.begin(), path.end());
        int reg_of_val[33];
        std::memcpy(reg_of_val, sv_reg_by_val, sizeof(reg_of_val));
        int next_reg = n_sv;
        std::vector<Instr> prog;
        for (int32_t idx : path) {
            const BfsNode& nd = q[idx];
            int ra = reg_of_val[nd.va], rb = reg_of_val[nd.vb];
            if (ra < 0 || rb < 0 || next_reg >= p.registers) return {};
            int rd = next_reg++;
            prog.push_back({nd.op, static_cast<uint8_t>(ra), static_cast<uint8_t>(rb),
                            static_cast<uint8_t>(rd)});
            reg_of_val[nd.vd] = rd;
        }
        return prog;
    }

    // Case 2: compact sorted-value-set BFS for max_target <= 256, n_targets <= 8 (up to depth 6).
    const int vl_eff = static_cast<int>(std::min<i64>(p.value_limit, 512));
    struct SmallState {
        std::array<uint16_t, 16> vals;
        uint8_t nv = 0;
        uint8_t cov_mask = 0;
        int32_t parent = -1;
        uint8_t op = 0;
        uint16_t va = 0, vb = 0, vd = 0;
        uint8_t depth = 0;
    };
    const uint8_t full_cov = static_cast<uint8_t>((1U << uncovered.size()) - 1U);
    SmallState init{};
    std::unordered_map<int, int> sv_reg;
    for (int i = 0; i < n_sv; ++i) {
        i64 v = p.starting_values[i];
        if (v >= 1 && v <= vl_eff && sv_reg.find(static_cast<int>(v)) == sv_reg.end()) {
            sv_reg[static_cast<int>(v)] = i;
            if (init.nv < 16) init.vals[init.nv++] = static_cast<uint16_t>(v);
        }
    }
    std::sort(init.vals.begin(), init.vals.begin() + init.nv);

    auto hash_state = [](const SmallState& st) -> u64 {
        u64 h = splitmix64(st.nv);
        for (uint8_t i = 0; i < st.nv; ++i) h = splitmix64(h ^ st.vals[i]);
        return h;
    };

    static constexpr size_t MAX_ST2 = 45000;
    static constexpr uint8_t MAX_D2 = 6;
    std::vector<SmallState> q;
    q.reserve(8192);
    q.push_back(init);
    std::unordered_set<u64> seen;
    seen.reserve(32768);
    seen.insert(hash_state(init));

    int32_t goal = -1;
    for (size_t head = 0; head < q.size(); ++head) {
        const SmallState cur = q[head];
        if (cur.depth >= MAX_D2 || cur.nv >= 16) continue;
        auto try_op = [&](uint8_t op, uint16_t a, uint16_t b, int res) -> bool {
            if (res < 1 || res > vl_eff) return false;
            for (uint8_t k = 0; k < cur.nv; ++k)
                if (cur.vals[k] == static_cast<uint16_t>(res)) return false;
            SmallState nxt = cur;
            nxt.vals[nxt.nv++] = static_cast<uint16_t>(res);
            // Insertion-sort last element
            for (int k = nxt.nv - 1; k > 0 && nxt.vals[k] < nxt.vals[k - 1]; --k) {
                std::swap(nxt.vals[k], nxt.vals[k - 1]);
            }
            for (size_t ti = 0; ti < uncovered.size(); ++ti) {
                if (uncovered[ti] == res) nxt.cov_mask |= static_cast<uint8_t>(1U << ti);
            }
            nxt.parent = static_cast<int32_t>(head);
            nxt.op = op;
            nxt.va = a;
            nxt.vb = b;
            nxt.vd = static_cast<uint16_t>(res);
            nxt.depth = static_cast<uint8_t>(cur.depth + 1);
            if (nxt.cov_mask == full_cov) {
                goal = static_cast<int32_t>(q.size());
                q.push_back(nxt);
                return true;
            }
            if (q.size() >= MAX_ST2) return false;
            // Prune if remaining targets exceed remaining depth
            int rem_t = static_cast<int>(uncovered.size()) - __builtin_popcount(nxt.cov_mask);
            if (rem_t > MAX_D2 - nxt.depth) return false;
            u64 h = hash_state(nxt);
            if (seen.insert(h).second) q.push_back(nxt);
            return false;
        };

        for (uint8_t i = 0; i < cur.nv && goal < 0; ++i) {
            uint16_t a = cur.vals[i];
            for (uint8_t j = i; j < cur.nv && goal < 0; ++j) {
                uint16_t b = cur.vals[j];
                if (a + b <= vl_eff && try_op(OP_ADD, a, b, a + b)) break;
                if (static_cast<int>(a) * b <= vl_eff && try_op(OP_MUL, a, b, static_cast<int>(a) * b)) break;
                if (b > a && try_op(OP_SUB, b, a, b - a)) break;
                if (a > 0 && (b % a) == 0 && try_op(OP_DIV, b, a, b / a)) break;
            }
        }
        if (goal >= 0) break;
    }
    if (goal < 0) return {};

    std::vector<int32_t> path;
    for (int32_t c = goal; c > 0; c = q[c].parent) path.push_back(c);
    std::reverse(path.begin(), path.end());
    std::unordered_map<int, int> reg_of = sv_reg;
    int next_reg = n_sv;
    std::vector<Instr> prog;
    for (int32_t idx : path) {
        const SmallState& nd = q[idx];
        auto ia = reg_of.find(nd.va);
        auto ib = reg_of.find(nd.vb);
        if (ia == reg_of.end() || ib == reg_of.end() || next_reg >= p.registers) return {};
        int rd = next_reg++;
        prog.push_back({nd.op, static_cast<uint8_t>(ia->second), static_cast<uint8_t>(ib->second),
                        static_cast<uint8_t>(rd)});
        reg_of[nd.vd] = rd;
    }
    return prog;
}

// ---------- Continued-Fraction Convergents & Exact Edmonds' Chu-Liu MCA ----------

static std::vector<std::pair<i64, i64>> get_cf_convergents(i64 num, i64 den, i64 max_pq = 128) {
    std::vector<std::pair<i64, i64>> out;
    if (num <= 0 || den <= 0) return out;
    i64 p0 = 0, p1 = 1;
    i64 q0 = 1, q1 = 0;
    i64 x = num, y = den;
    while (y != 0) {
        i64 q = x / y;
        i128 p2 = static_cast<i128>(q) * p1 + p0;
        i128 q2 = static_cast<i128>(q) * q1 + q0;
        if (p2 > max_pq || q2 > max_pq) {
            i64 kmax = q;
            if (p1 > 0) kmax = std::min(kmax, (max_pq - p0) / p1);
            if (q1 > 0) kmax = std::min(kmax, (max_pq - q0) / q1);
            if (kmax >= 1) {
                i64 ps = kmax * p1 + p0;
                i64 qs = kmax * q1 + q0;
                if (ps >= 1 && ps <= max_pq && qs >= 1 && qs <= max_pq) {
                    out.push_back({ps, qs});
                }
            }
            break;
        }
        if (p2 >= 1 && q2 >= 1) out.push_back({static_cast<i64>(p2), static_cast<i64>(q2)});
        p0 = p1;
        p1 = static_cast<i64>(p2);
        q0 = q1;
        q1 = static_cast<i64>(q2);
        i64 rem = x - q * y;
        x = y;
        y = rem;
    }
    return out;
}

struct DirEdge {
    int u;
    int v;
    int w;
    int spec_idx;
};

struct McaResult {
    bool valid = false;
    int total_cost = INF_COST;
    std::vector<int> parent;
    std::vector<int> in_spec_idx;
};

static McaResult solve_mca(int n_nodes, const std::vector<DirEdge>& edges) {
    McaResult res;
    if (n_nodes <= 1) {
        res.valid = true;
        res.total_cost = 0;
        res.parent.assign(n_nodes, -1);
        res.in_spec_idx.assign(n_nodes, -1);
        return res;
    }

    struct WorkEdge {
        int u, v, w;
        int orig_u, orig_v, orig_spec;
    };

    std::function<bool(int, int, const std::vector<WorkEdge>&, std::vector<WorkEdge>&)> rec =
        [&](int n, int root, const std::vector<WorkEdge>& cur_edges,
            std::vector<WorkEdge>& chosen_out) -> bool {
        std::vector<int> min_in(n, INF_COST);
        std::vector<int> min_idx(n, -1);
        for (int idx = 0; idx < static_cast<int>(cur_edges.size()); ++idx) {
            const WorkEdge& e = cur_edges[idx];
            if (e.u == e.v || e.v == root) continue;
            if (e.w < min_in[e.v]) {
                min_in[e.v] = e.w;
                min_idx[e.v] = idx;
            }
        }
        for (int v = 0; v < n; ++v) {
            if (v == root) continue;
            if (min_idx[v] < 0) return false;
        }

        // Detect cycles in chosen incoming edges.
        std::vector<int> comp(n, -1);
        std::vector<int> vis(n, -1);
        int comp_cnt = 0;
        for (int v = 0; v < n; ++v) {
            if (v == root) continue;
            int cur = v;
            while (cur != root && vis[cur] != v && comp[cur] == -1) {
                vis[cur] = v;
                cur = cur_edges[min_idx[cur]].u;
            }
            if (cur != root && comp[cur] == -1) {
                int c = comp_cnt++;
                int x = cur;
                do {
                    comp[x] = c;
                    x = cur_edges[min_idx[x]].u;
                } while (x != cur);
            }
        }

        if (comp_cnt == 0) {
            chosen_out.clear();
            for (int v = 0; v < n; ++v) {
                if (v != root) chosen_out.push_back(cur_edges[min_idx[v]]);
            }
            return true;
        }

        for (int v = 0; v < n; ++v) {
            if (comp[v] == -1) comp[v] = comp_cnt++;
        }

        std::vector<WorkEdge> next_edges;
        next_edges.reserve(cur_edges.size());
        for (const WorkEdge& e : cur_edges) {
            int cu = comp[e.u];
            int cv = comp[e.v];
            if (cu == cv) continue;
            int nw = e.w - (e.v == root ? 0 : min_in[e.v]);
            next_edges.push_back({cu, cv, nw, e.orig_u, e.orig_v, e.orig_spec});
        }

        std::vector<WorkEdge> contracted_chosen;
        if (!rec(comp_cnt, comp[root], next_edges, contracted_chosen)) return false;

        // Expand contracted solution back to original vertices:
        // keep every cycle edge EXCEPT the one entering the vertex entered by the external edge.
        std::vector<uint8_t> has_external(n, 0);
        chosen_out.clear();
        chosen_out.reserve(n - 1);
        for (const WorkEdge& ce : contracted_chosen) {
            chosen_out.push_back(ce);
            // Find original vertex inside this level whose orig_v matches ce.orig_v
            for (int idx = 0; idx < static_cast<int>(cur_edges.size()); ++idx) {
                const WorkEdge& e = cur_edges[idx];
                if (e.orig_u == ce.orig_u && e.orig_v == ce.orig_v && e.orig_spec == ce.orig_spec) {
                    has_external[e.v] = 1;
                    break;
                }
            }
        }
        for (int v = 0; v < n; ++v) {
            if (v == root || has_external[v]) continue;
            // Only vertices inside a cycle without an external incoming edge keep min_idx[v]
            bool in_cycle = false;
            int cv = comp[v];
            for (int u = 0; u < n; ++u) {
                if (u != v && comp[u] == cv) {
                    in_cycle = true;
                    break;
                }
            }
            if (in_cycle) chosen_out.push_back(cur_edges[min_idx[v]]);
        }
        return true;
    };

    std::vector<WorkEdge> init_edges;
    init_edges.reserve(edges.size());
    for (const DirEdge& e : edges) {
        if (e.u >= 0 && e.u < n_nodes && e.v >= 1 && e.v < n_nodes && e.u != e.v && e.w < INF_COST) {
            init_edges.push_back({e.u, e.v, e.w, e.u, e.v, e.spec_idx});
        }
    }

    std::vector<WorkEdge> chosen;
    if (!rec(n_nodes, 0, init_edges, chosen)) return res;

    res.parent.assign(n_nodes, -1);
    res.in_spec_idx.assign(n_nodes, -1);
    int total = 0;
    // Map back original weights
    for (const WorkEdge& e : chosen) {
        if (e.orig_v < 1 || e.orig_v >= n_nodes) return McaResult{};
        res.parent[e.orig_v] = e.orig_u;
        res.in_spec_idx[e.orig_v] = e.orig_spec;
    }
    for (int v = 1; v < n_nodes; ++v) {
        if (res.parent[v] < 0) return McaResult{};
        int best_w = INF_COST;
        for (const DirEdge& de : edges) {
            if (de.u == res.parent[v] && de.v == v && de.spec_idx == res.in_spec_idx[v]) {
                best_w = std::min(best_w, de.w);
            }
        }
        if (best_w >= INF_COST) return McaResult{};
        total += best_w;
    }
    // Verify reachability from root 0 (no disconnected cycles)
    std::vector<uint8_t> reach(n_nodes, 0);
    reach[0] = 1;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int v = 1; v < n_nodes; ++v) {
            if (!reach[v] && reach[res.parent[v]]) {
                reach[v] = 1;
                changed = true;
            }
        }
    }
    for (int v = 1; v < n_nodes; ++v) {
        if (!reach[v]) return McaResult{};
    }

    res.valid = true;
    res.total_cost = total;
    return res;
}

// ---------- Fast 45-Pool + 3-Scratch (s0, s1, s2) Engine (StructPool) ----------

struct R1Entry {
    uint8_t op;
    uint8_t ra;
    uint8_t rb;
};

struct TwoOpTable {
    struct Slot {
        i64 rem;
        uint64_t mask;
        uint8_t m_idx;  // 0xFF = empty
    };
    std::vector<Slot> slots;
    size_t mask = 0;

    static inline u64 hash_key(uint8_t m_idx, i64 rem) {
        return splitmix64(static_cast<u64>(rem) ^ (static_cast<u64>(m_idx) * 0x9e3779b97f4a7c15ULL));
    }

    void build(const std::vector<i64>& pvals, bool is_minus) {
        const size_t P = pvals.size();
        size_t cap = next_pow2(P * P * 2 + 64);
        slots.assign(cap, {0, 0ULL, 0xFF});
        mask = cap - 1;
        for (size_t mi = 0; mi < P; ++mi) {
            i64 m = pvals[mi];
            if (m < 2) continue;
            for (size_t ri = 0; ri < P; ++ri) {
                i64 rem = pvals[ri] % m;
                if (is_minus) rem = (rem == 0) ? 0 : (m - rem);
                size_t idx = static_cast<size_t>(hash_key(static_cast<uint8_t>(mi), rem)) & mask;
                while (true) {
                    Slot& s = slots[idx];
                    if (s.m_idx == 0xFF) {
                        s = {rem, (1ULL << ri), static_cast<uint8_t>(mi)};
                        break;
                    }
                    if (s.m_idx == static_cast<uint8_t>(mi) && s.rem == rem) {
                        s.mask |= (1ULL << ri);
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
            }
        }
    }

    inline uint64_t find_mask(uint8_t m_idx, i64 rem) const {
        if (slots.empty()) return 0ULL;
        size_t idx = static_cast<size_t>(hash_key(m_idx, rem)) & mask;
        while (true) {
            const Slot& s = slots[idx];
            if (s.m_idx == 0xFF) return 0ULL;
            if (s.m_idx == m_idx && s.rem == rem) return s.mask;
            idx = (idx + 1) & mask;
        }
    }
};

struct ThreeOpTable {
    struct Slot {
        i64 rem;
        uint16_t idx0;
        uint16_t idx1;
        uint8_t m_idx;  // 0xFF = empty
    };
    std::vector<Slot> slots;
    size_t mask = 0;
    size_t used = 0;

    static inline u64 hash_key(uint8_t m_idx, i64 rem) {
        return splitmix64(static_cast<u64>(rem) ^ (static_cast<u64>(m_idx) * 0x9e3779b97f4a7c15ULL));
    }

    void init(size_t cap_est) {
        size_t cap = next_pow2(cap_est);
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
            if (s.m_idx != 0xFF) {
                size_t idx = static_cast<size_t>(hash_key(s.m_idx, s.rem)) & mask;
                while (slots[idx].m_idx != 0xFF) idx = (idx + 1) & mask;
                slots[idx] = s;
            }
        }
    }

    void insert(uint8_t m_idx, i64 rem, uint16_t r1_idx, i64 v, const std::vector<i64>& r1_vals,
                bool keep_largest_first) {
        if ((used + 1) * 2 >= slots.size()) grow();
        size_t idx = static_cast<size_t>(hash_key(m_idx, rem)) & mask;
        while (true) {
            Slot& s = slots[idx];
            if (s.m_idx == 0xFF) {
                s = {rem, r1_idx, 0xFFFF, m_idx};
                ++used;
                return;
            }
            if (s.m_idx == m_idx && s.rem == rem) {
                if (s.idx1 == 0xFFFF) {
                    bool swap_ord = keep_largest_first ? (v > r1_vals[s.idx0]) : (v < r1_vals[s.idx0]);
                    if (swap_ord) {
                        s.idx1 = s.idx0;
                        s.idx0 = r1_idx;
                    } else {
                        s.idx1 = r1_idx;
                    }
                } else {
                    if (keep_largest_first) {
                        if (v > r1_vals[s.idx0]) s.idx0 = r1_idx;
                        else if (v < r1_vals[s.idx1]) s.idx1 = r1_idx;
                    } else {
                        if (v < r1_vals[s.idx0]) s.idx0 = r1_idx;
                        else if (v > r1_vals[s.idx1]) s.idx1 = r1_idx;
                    }
                }
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    inline const Slot* find(uint8_t m_idx, i64 rem) const {
        if (slots.empty()) return nullptr;
        size_t idx = static_cast<size_t>(hash_key(m_idx, rem)) & mask;
        while (true) {
            const Slot& s = slots[idx];
            if (s.m_idx == 0xFF) return nullptr;
            if (s.m_idx == m_idx && s.rem == rem) return &s;
            idx = (idx + 1) & mask;
        }
    }
};

struct StructPool {
    const Puzzle& puzzle;
    i64 vl;
    int R;
    int beam_w;
    int max_cost;
    R2Table& r2_table;

    uint8_t s0 = 0, s1 = 0, s2 = 0;
    int max_pool = 0;
    std::vector<uint8_t> free_pool_regs;

    std::vector<i64> pvals;
    std::vector<uint8_t> pregs;
    std::vector<uint8_t> p_is_seed;
    std::vector<uint8_t> p_is_hub;
    std::vector<uint32_t> p_last_used;
    std::vector<uint32_t> p_use_count;
    int reg_to_slot[64];
    bool pinned_reg[64];  // Protected registers (live DAG/MCA parents cannot be evicted!)
    uint32_t clock_tick = 1;

    FlatValMap<uint8_t> pool_map;
    std::vector<i64> r1_vals;
    std::vector<R1Entry> r1_entries;
    FlatValMap<uint16_t> r1_map;
    std::vector<uint16_t> r1_med_idx;
    std::vector<FastDiv> r1_med_fdiv;
    std::vector<FastDiv> fdivs;
    TwoOpTable two_plus, two_minus;
    ThreeOpTable three_plus, three_minus;
    GenValSet beam_seen;
    std::vector<Instr> init_ops;
    bool tables_dirty = true;

    StructPool(const Puzzle& p, int bw, int mc, R2Table& r2t)
        : puzzle(p), vl(p.value_limit), R(p.registers), beam_w(bw), max_cost(mc), r2_table(r2t) {
        s0 = static_cast<uint8_t>(R - 1);
        s1 = static_cast<uint8_t>(R - 2);
        s2 = static_cast<uint8_t>(R - 3);
        max_pool = R - 3;
        beam_seen.init(262144);
        std::memset(reg_to_slot, -1, sizeof(reg_to_slot));
        std::memset(pinned_reg, 0, sizeof(pinned_reg));
    }

    void reset_to_starting() {
        init_ops.clear();
        pvals.clear();
        pregs.clear();
        p_is_seed.clear();
        p_is_hub.clear();
        p_last_used.clear();
        p_use_count.clear();
        free_pool_regs.clear();
        std::memset(reg_to_slot, -1, sizeof(reg_to_slot));
        std::memset(pinned_reg, 0, sizeof(pinned_reg));
        clock_tick = 1;

        pool_map.init(128);
        const int n_sv = static_cast<int>(puzzle.starting_values.size());
        for (int i = 0; i < n_sv && i < max_pool; ++i) {
            i64 v = puzzle.starting_values[i];
            if (pool_map.find(v) == nullptr) {
                int sl = static_cast<int>(pvals.size());
                pvals.push_back(v);
                pregs.push_back(static_cast<uint8_t>(i));
                p_is_seed.push_back(1);
                p_is_hub.push_back(0);
                p_last_used.push_back(1);
                p_use_count.push_back(2);
                reg_to_slot[i] = sl;
                pool_map.insert_if_absent(v, static_cast<uint8_t>(i));
            } else {
                free_pool_regs.push_back(static_cast<uint8_t>(i));
            }
        }
        for (int r = max_pool - 1; r >= n_sv; --r) {
            free_pool_regs.push_back(static_cast<uint8_t>(r));
        }

        // Ensure 1 is present if possible
        if (pool_map.find(1LL) == nullptr && !free_pool_regs.empty() && n_sv > 0) {
            uint8_t dst = free_pool_regs.back();
            free_pool_regs.pop_back();
            init_ops.push_back({OP_DIV, 0, 0, dst});
            int sl = static_cast<int>(pvals.size());
            pvals.push_back(1LL);
            pregs.push_back(dst);
            p_is_seed.push_back(1);
            p_is_hub.push_back(0);
            p_last_used.push_back(1);
            p_use_count.push_back(4);
            reg_to_slot[dst] = sl;
            pool_map.insert_if_absent(1LL, dst);
        }
        tables_dirty = true;
    }

    // Build a compact seed dictionary of size <= K_seed biased toward `fav_vals` (frequent primes/hubs).
    bool build_seed(int K_seed, i64 max_d, const std::vector<i64>& uncovered,
                    const std::vector<std::pair<i64, int>>& fav_vals) {
        reset_to_starting();
        K_seed = std::min(K_seed, max_pool);
        if (static_cast<int>(pvals.size()) >= K_seed) {
            rebuild_tables();
            return true;
        }

        std::unordered_map<i64, int> fav_bonus;
        for (const auto& kv : fav_vals) fav_bonus[kv.first] = kv.second;

        auto has_val = [&](i64 v) -> bool { return pool_map.find(v) != nullptr; };

        while (static_cast<int>(pvals.size()) < K_seed && !free_pool_regs.empty()) {
            i64 best_v = -1;
            double best_score = -1e18;
            Instr best_ins{0, 0, 0, 0};

            const size_t P = pvals.size();
            for (size_t i = 0; i < P; ++i) {
                i64 a = pvals[i];
                uint8_t ra = pregs[i];
                for (size_t j = i; j < P; ++j) {
                    i64 b = pvals[j];
                    uint8_t rb = pregs[j];

                    auto consider = [&](uint8_t op, uint8_t ri, uint8_t rj, i64 cand) {
                        if (cand < 2 || cand > max_d || cand > vl || has_val(cand)) return;
                        double sc = 0.0;
                        // Uncovered target bonus
                        if (std::binary_search(uncovered.begin(), uncovered.end(), cand)) {
                            sc += 10000.0;
                        }
                        // Favorite prime/factor bonus
                        auto fit = fav_bonus.find(cand);
                        if (fit != fav_bonus.end()) {
                            sc += 800.0 + 180.0 * static_cast<double>(fit->second);
                        }
                        // Small useful building blocks (2, 3, 5, 7, 11, 13, 16, ...)
                        if (cand <= 32) {
                            sc += 260.0 - 4.0 * static_cast<double>(cand);
                            if (cand == 2 || cand == 3 || cand == 5 || cand == 7) sc += 300.0;
                        } else if (cand <= 256) {
                            sc += 90.0;
                        }
                        // Log-scale coverage spread
                        double lg = std::log2(static_cast<double>(cand));
                        double min_lg_dist = 100.0;
                        for (i64 pv : pvals) {
                            if (pv >= 2) {
                                double d = std::fabs(lg - std::log2(static_cast<double>(pv)));
                                if (d < min_lg_dist) min_lg_dist = d;
                            }
                        }
                        sc += min_lg_dist * 45.0;
                        // Slight preference for odd / prime-like diversity
                        if (cand > 16 && (cand & 1LL)) sc += 12.0;
                        if (sc > best_score) {
                            best_score = sc;
                            best_v = cand;
                            best_ins = {op, ri, rj, 0};
                        }
                    };

                    i64 out = 0;
                    if (eval_op_safe(OP_ADD, a, b, vl, out)) consider(OP_ADD, ra, rb, out);
                    if (eval_op_safe(OP_MUL, a, b, vl, out)) consider(OP_MUL, ra, rb, out);
                    if (a > b && eval_op_safe(OP_SUB, a, b, vl, out)) consider(OP_SUB, ra, rb, out);
                    if (b > a && eval_op_safe(OP_SUB, b, a, vl, out)) consider(OP_SUB, rb, ra, out);
                    if (b > 1 && a > b && (a % b) == 0 && eval_op_safe(OP_DIV, a, b, vl, out))
                        consider(OP_DIV, ra, rb, out);
                    if (a > 1 && b > a && (b % a) == 0 && eval_op_safe(OP_DIV, b, a, vl, out))
                        consider(OP_DIV, rb, ra, out);
                }
            }
            if (best_v < 0) break;
            uint8_t dst = free_pool_regs.back();
            free_pool_regs.pop_back();
            best_ins.d = dst;
            init_ops.push_back(best_ins);
            int sl = static_cast<int>(pvals.size());
            pvals.push_back(best_v);
            pregs.push_back(dst);
            p_is_seed.push_back(best_v <= 64 ? 1 : 0);
            p_is_hub.push_back(0);
            p_last_used.push_back(1);
            p_use_count.push_back(1);
            reg_to_slot[dst] = sl;
            pool_map.insert_if_absent(best_v, dst);
        }

        rebuild_tables();
        return true;
    }

    // Add a newly computed value into a specific free register (or update an evicted slot).
    void register_value_in_pool(i64 val, uint8_t reg, bool is_hub = false) {
        int existing_sl = reg_to_slot[reg];
        if (existing_sl >= 0) {
            i64 old_v = pvals[existing_sl];
            if (old_v != val) {
                // Rebuild pool_map cleanly on overwrite
                pvals[existing_sl] = val;
                p_is_hub[existing_sl] = is_hub ? 1 : 0;
                p_last_used[existing_sl] = ++clock_tick;
                p_use_count[existing_sl] = 1;
                pool_map.init(pvals.size() * 2 + 16);
                for (size_t i = 0; i < pvals.size(); ++i) {
                    pool_map.insert_if_absent(pvals[i], pregs[i]);
                }
                tables_dirty = true;
            }
            return;
        }
        // Remove reg from free_pool_regs if present
        auto it = std::find(free_pool_regs.begin(), free_pool_regs.end(), reg);
        if (it != free_pool_regs.end()) free_pool_regs.erase(it);

        int sl = static_cast<int>(pvals.size());
        pvals.push_back(val);
        pregs.push_back(reg);
        p_is_seed.push_back(0);
        p_is_hub.push_back(is_hub ? 1 : 0);
        p_last_used.push_back(++clock_tick);
        p_use_count.push_back(1);
        reg_to_slot[reg] = sl;
        pool_map.insert_if_absent(val, reg);
        tables_dirty = true;
    }

    void rebuild_tables() {
        const size_t P = pvals.size();
        r1_vals.clear();
        r1_entries.clear();
        r1_vals.reserve(P * P * 2);
        r1_entries.reserve(P * P * 2);
        r1_map.init(P * P * 2 + 64);

        auto add_r1 = [&](i64 v, uint8_t op, uint8_t ra, uint8_t rb) {
            if (v < 1 || v > vl) return;
            if (pool_map.find(v) != nullptr) return;
            uint16_t idx = static_cast<uint16_t>(r1_vals.size());
            if (r1_vals.size() >= 60000) return;
            if (r1_map.insert_if_absent(v, idx)) {
                r1_vals.push_back(v);
                r1_entries.push_back({op, ra, rb});
            }
        };

        for (size_t i = 0; i < P; ++i) {
            i64 a = pvals[i];
            uint8_t ra = pregs[i];
            for (size_t j = i; j < P; ++j) {
                i64 b = pvals[j];
                uint8_t rb = pregs[j];
                i64 out = 0;
                if (eval_op_safe(OP_ADD, a, b, vl, out)) add_r1(out, OP_ADD, ra, rb);
                if (eval_op_safe(OP_MUL, a, b, vl, out)) add_r1(out, OP_MUL, ra, rb);
                if (a > b && eval_op_safe(OP_SUB, a, b, vl, out)) add_r1(out, OP_SUB, ra, rb);
                if (b > a && eval_op_safe(OP_SUB, b, a, vl, out)) add_r1(out, OP_SUB, rb, ra);
                if (b > 1 && a > b && (a % b) == 0) add_r1(a / b, OP_DIV, ra, rb);
                if (a > 1 && b > a && (b % a) == 0) add_r1(b / a, OP_DIV, rb, ra);
            }
        }

        // Build R2 table: R1 op V (and R1 op R1-self)
        r2_table.clear();
        const size_t NR1 = r1_vals.size();
        for (size_t idx = 0; idx < NR1 && !r2_table.full; ++idx) {
            i64 v1 = r1_vals[idx];
            const R1Entry& e1 = r1_entries[idx];
            // Self-ops: v1 + v1, v1 * v1
            i64 out = 0;
            if (eval_op_safe(OP_ADD, v1, v1, vl, out) && pool_map.find(out) == nullptr &&
                r1_map.find(out) == nullptr) {
                r2_table.insert_if_absent(out, pack_r2_recipe(e1.ra, e1.rb, R2_SELF_RC, e1.op, R2_OP_ADD));
            }
            if (eval_op_safe(OP_MUL, v1, v1, vl, out) && pool_map.find(out) == nullptr &&
                r1_map.find(out) == nullptr) {
                r2_table.insert_if_absent(out, pack_r2_recipe(e1.ra, e1.rb, R2_SELF_RC, e1.op, R2_OP_MUL));
            }
            for (size_t k = 0; k < P && !r2_table.full; ++k) {
                i64 c = pvals[k];
                uint8_t rc = pregs[k];
                if (eval_op_safe(OP_ADD, v1, c, vl, out) && pool_map.find(out) == nullptr &&
                    r1_map.find(out) == nullptr) {
                    r2_table.insert_if_absent(out, pack_r2_recipe(e1.ra, e1.rb, rc, e1.op, R2_OP_ADD));
                }
                if (v1 > c && eval_op_safe(OP_SUB, v1, c, vl, out) && pool_map.find(out) == nullptr &&
                    r1_map.find(out) == nullptr) {
                    r2_table.insert_if_absent(out, pack_r2_recipe(e1.ra, e1.rb, rc, e1.op, R2_OP_SUB));
                }
                if (c > v1 && eval_op_safe(OP_SUB, c, v1, vl, out) && pool_map.find(out) == nullptr &&
                    r1_map.find(out) == nullptr) {
                    r2_table.insert_if_absent(out, pack_r2_recipe(e1.ra, e1.rb, rc, e1.op, R2_OP_RSUB));
                }
                if (eval_op_safe(OP_MUL, v1, c, vl, out) && pool_map.find(out) == nullptr &&
                    r1_map.find(out) == nullptr) {
                    r2_table.insert_if_absent(out, pack_r2_recipe(e1.ra, e1.rb, rc, e1.op, R2_OP_MUL));
                }
                if (c > 1 && v1 > c && (v1 % c) == 0) {
                    i64 q = v1 / c;
                    if (pool_map.find(q) == nullptr && r1_map.find(q) == nullptr) {
                        r2_table.insert_if_absent(q, pack_r2_recipe(e1.ra, e1.rb, rc, e1.op, R2_OP_DIV));
                    }
                }
                if (v1 > 1 && c > v1 && (c % v1) == 0) {
                    i64 q = c / v1;
                    if (pool_map.find(q) == nullptr && r1_map.find(q) == nullptr) {
                        r2_table.insert_if_absent(q, pack_r2_recipe(e1.ra, e1.rb, rc, e1.op, R2_OP_RDIV));
                    }
                }
            }
        }

        fdivs.resize(P);
        for (size_t i = 0; i < P; ++i) fdivs[i].init(pvals[i]);

        two_plus.build(pvals, false);
        two_minus.build(pvals, true);

        // Build ThreeOpTable for medium moduli m >= 4 and R1 values <= 2M (using FastDiv!)
        three_plus.init(std::min<size_t>(NR1 * 4 + 128, 32768));
        three_minus.init(std::min<size_t>(NR1 * 4 + 128, 32768));
        const size_t r1_three_lim = std::min<size_t>(NR1, 2000);
        for (size_t mi = 0; mi < P; ++mi) {
            i64 m = pvals[mi];
            if (m < 4 || m > MEDIUM_ANCHOR_MAX) continue;
            for (size_t r1i = 0; r1i < r1_three_lim; ++r1i) {
                i64 rv = r1_vals[r1i];
                if (rv > MEDIUM_ANCHOR_MAX) continue;
                i64 q_tmp = 0, rem = 0;
                fdivs[mi].divmod(rv, q_tmp, rem);
                three_plus.insert(static_cast<uint8_t>(mi), rem, static_cast<uint16_t>(r1i), rv,
                                  r1_vals, true);
                i64 rem_m = (rem == 0) ? 0 : (m - rem);
                three_minus.insert(static_cast<uint8_t>(mi), rem_m, static_cast<uint16_t>(r1i), rv,
                                   r1_vals, false);
            }
        }

        // Build diverse bit-length-stratified M-in-R1 list (<= 160 entries) for Unified M-in-R1 jump scans!
        r1_med_idx.clear();
        r1_med_fdiv.clear();
        if (NR1 > 0) {
            std::array<std::vector<std::pair<i64, uint16_t>>, 64> by_bits;
            for (size_t idx = 0; idx < NR1; ++idx) {
                i64 v = r1_vals[idx];
                if (v >= 64) {
                    int b = bitlen64(v);
                    if (b >= 6 && b < 64) by_bits[b].push_back({v, static_cast<uint16_t>(idx)});
                }
            }
            std::vector<std::pair<i64, uint16_t>> picked;
            picked.reserve(180);
            for (int b = 6; b < 64; ++b) {
                auto& bv = by_bits[b];
                if (bv.empty()) continue;
                std::sort(bv.begin(), bv.end());
                size_t want = (b >= 10 && b <= 36) ? 5 : 3;
                if (bv.size() <= want) {
                    for (const auto& kv : bv) picked.push_back(kv);
                } else {
                    for (size_t k = 0; k < want; ++k) {
                        size_t pos = (k * (bv.size() - 1)) / (want - 1);
                        picked.push_back(bv[pos]);
                    }
                }
            }
            std::sort(picked.begin(), picked.end());
            for (const auto& kv : picked) {
                r1_med_idx.push_back(kv.second);
                FastDiv fd;
                fd.init(kv.first);
                r1_med_fdiv.push_back(fd);
            }
        }

        tables_dirty = false;
    }

    inline void ensure_tables() {
        if (tables_dirty) rebuild_tables();
    }

    // Emit R2 recipe into `dest` using only `dest` (no extra scratch needed!).
    static inline void emit_r2_recipe(uint32_t recipe, uint8_t dest, std::vector<Instr>& out) {
        uint8_t ra = static_cast<uint8_t>(recipe & 63U);
        uint8_t rb = static_cast<uint8_t>((recipe >> 6) & 63U);
        uint8_t rc = static_cast<uint8_t>((recipe >> 12) & 63U);
        uint8_t op1 = static_cast<uint8_t>((recipe >> 18) & 3U);
        uint8_t op2 = static_cast<uint8_t>((recipe >> 20) & 7U);
        out.push_back({op1, ra, rb, dest});
        uint8_t r2src = (rc == R2_SELF_RC) ? dest : rc;
        if (op2 == R2_OP_ADD) out.push_back({OP_ADD, dest, r2src, dest});
        else if (op2 == R2_OP_SUB) out.push_back({OP_SUB, dest, r2src, dest});
        else if (op2 == R2_OP_RSUB) out.push_back({OP_SUB, r2src, dest, dest});
        else if (op2 == R2_OP_MUL) out.push_back({OP_MUL, dest, r2src, dest});
        else if (op2 == R2_OP_DIV) out.push_back({OP_DIV, dest, r2src, dest});
        else out.push_back({OP_DIV, r2src, dest, dest});
    }

    // Fast cost <= 2 lookup (0 = in pool, 1 = R1, 2 = R2, 99 = not found)
    inline int fast_cost_le2(i64 x) const {
        if (x < 1 || x > vl) return 99;
        if (pool_map.find(x) != nullptr) return 0;
        if (r1_map.find(x) != nullptr) return 1;
        if (r2_table.contains(x)) return 2;
        return 99;
    }

    // Emit value x with cost <= 2 into `dest` (if cost == 0, sets out_reg = pool reg and emits 0 ops).
    bool emit_le2(i64 x, uint8_t dest, uint8_t& out_reg, std::vector<Instr>& out) const {
        if (x < 1 || x > vl) return false;
        if (const uint8_t* pr = pool_map.find(x)) {
            out_reg = *pr;
            return true;
        }
        if (const uint16_t* r1i = r1_map.find(x)) {
            const R1Entry& e = r1_entries[*r1i];
            out.push_back({e.op, e.ra, e.rb, dest});
            out_reg = dest;
            return true;
        }
        uint32_t rec = 0;
        if (r2_table.find(x, rec)) {
            emit_r2_recipe(rec, dest, out);
            out_reg = dest;
            return true;
        }
        return false;
    }

    // Fast R2 op V check (uses only `dest`, O(P) lookups, no R1xR1 scan!)
    bool try_emit_r2_op_v(i64 x, uint8_t dest, std::vector<Instr>& out) const {
        if (x < 1 || x > vl) return false;
        const size_t P = pvals.size();
        uint32_t rec = 0;
        for (size_t k = 0; k < P; ++k) {
            i64 c = pvals[k];
            uint8_t rc = pregs[k];
            if (x > c && r2_table.find(x - c, rec)) {
                emit_r2_recipe(rec, dest, out);
                out.push_back({OP_ADD, dest, rc, dest});
                return true;
            }
            if (static_cast<i128>(x) + c <= vl && r2_table.find(x + c, rec)) {
                emit_r2_recipe(rec, dest, out);
                out.push_back({OP_SUB, dest, rc, dest});
                return true;
            }
            if (c > x && r2_table.find(c - x, rec)) {
                emit_r2_recipe(rec, dest, out);
                out.push_back({OP_SUB, rc, dest, dest});
                return true;
            }
            if (c > 1 && (x % c) == 0 && r2_table.find(x / c, rec)) {
                emit_r2_recipe(rec, dest, out);
                out.push_back({OP_MUL, dest, rc, dest});
                return true;
            }
            if (c > 1 && static_cast<i128>(x) * c <= vl && r2_table.find(x * c, rec)) {
                emit_r2_recipe(rec, dest, out);
                out.push_back({OP_DIV, dest, rc, dest});
                return true;
            }
        }
        return false;
    }

    // Unified M-in-R1 jump scan: x = q * M +- r (M in r1_med_idx, q in V U R1 U R2, r in 0 U V U R1)
    // Emits into `dest` (`s0`) using `s1, s2` as scratch (total cost 3..6 ops!).
    bool try_r1_jump_emit(i64 x, int max_cost_allow, std::vector<Instr>& out) const {
        if (x < 128 || x > vl || max_cost_allow <= 3) return false;
        const size_t NM = r1_med_idx.size();
        int best_c = max_cost_allow;
        int best_mi = -1;
        i64 best_q = 0, best_r = 0;
        bool best_sub = false;

        for (size_t i = 0; i < NM; ++i) {
            i64 M = r1_med_fdiv[i].m;
            if (M > x) break;
            i64 q = 0, rem = 0;
            r1_med_fdiv[i].divmod(x, q, rem);
            // Case 1: x = q * M + rem
            if (q >= 2) {
                int cr = (rem == 0) ? 0 : ((pool_map.find(rem) != nullptr) ? 0 : ((r1_map.find(rem) != nullptr) ? 1 : 99));
                if (cr <= 1) {
                    int rem_ops = (rem == 0) ? 0 : (cr + 1);
                    if (2 + rem_ops < best_c) {
                        int cq = fast_cost_le2(q);
                        int tot = 1 + cq + 1 + rem_ops;
                        if (cq <= 2 && tot < best_c) {
                            best_c = tot;
                            best_mi = static_cast<int>(i);
                            best_q = q;
                            best_r = rem;
                            best_sub = false;
                        }
                    }
                }
            }
            // Case 2: x = (q + 1) * M - (M - rem)
            if (rem > 0) {
                i64 r2 = M - rem;
                i64 q2 = q + 1;
                if (static_cast<i128>(q2) * M <= vl) {
                    int cr = (pool_map.find(r2) != nullptr) ? 0 : ((r1_map.find(r2) != nullptr) ? 1 : 99);
                    if (cr <= 1 && 2 + cr + 1 < best_c) {
                        int cq = fast_cost_le2(q2);
                        int tot = 1 + cq + 1 + cr + 1;
                        if (cq <= 2 && tot < best_c) {
                            best_c = tot;
                            best_mi = static_cast<int>(i);
                            best_q = q2;
                            best_r = r2;
                            best_sub = true;
                        }
                    }
                }
            }
        }
        if (best_mi < 0) return false;
        const R1Entry& em = r1_entries[r1_med_idx[best_mi]];
        out.clear();
        // M -> s2, q -> s0, s0 = s0 * s2, r -> s1, s0 = s0 +- s1
        out.push_back({em.op, em.ra, em.rb, s2});
        uint8_t rq = s0;
        if (!emit_le2(best_q, s0, rq, out)) return false;
        out.push_back({OP_MUL, rq, s2, s0});
        if (best_r > 0) {
            uint8_t rr = s1;
            if (!emit_le2(best_r, s1, rr, out)) return false;
            out.push_back({best_sub ? OP_SUB : OP_ADD, s0, rr, s0});
        }
        return true;
    }

    // Check if x can be built in 3 ops into `dest` using `tmp` (dest != tmp):
    //   Case 1: R2 op V (uses only dest!)
    //   Case 2: R1 op R1 (computes R1_a into dest, R1_b into tmp, then dest = dest op tmp)
    bool try_emit_cost3(i64 x, uint8_t dest, uint8_t tmp, std::vector<Instr>& out) const {
        if (x < 1 || x > vl) return false;
        const size_t P = pvals.size();
        uint32_t rec = 0;
        // Case 1: R2 op V -> x
        for (size_t k = 0; k < P; ++k) {
            i64 c = pvals[k];
            uint8_t rc = pregs[k];
            // x = r2 + c => r2 = x - c
            if (x > c && r2_table.find(x - c, rec)) {
                emit_r2_recipe(rec, dest, out);
                out.push_back({OP_ADD, dest, rc, dest});
                return true;
            }
            // x = r2 - c => r2 = x + c <= vl
            if (static_cast<i128>(x) + c <= vl && r2_table.find(x + c, rec)) {
                emit_r2_recipe(rec, dest, out);
                out.push_back({OP_SUB, dest, rc, dest});
                return true;
            }
            // x = c - r2 => r2 = c - x
            if (c > x && r2_table.find(c - x, rec)) {
                emit_r2_recipe(rec, dest, out);
                out.push_back({OP_SUB, rc, dest, dest});
                return true;
            }
            // x = r2 * c => r2 = x / c
            if (c > 1 && (x % c) == 0 && r2_table.find(x / c, rec)) {
                emit_r2_recipe(rec, dest, out);
                out.push_back({OP_MUL, dest, rc, dest});
                return true;
            }
            // x = r2 / c => r2 = x * c <= vl
            if (c > 1 && static_cast<i128>(x) * c <= vl && r2_table.find(x * c, rec)) {
                emit_r2_recipe(rec, dest, out);
                out.push_back({OP_DIV, dest, rc, dest});
                return true;
            }
        }

        // Case 2: R1 op R1 -> x (using dest and tmp)
        if (dest != tmp) {
            const size_t NR1 = r1_vals.size();
            const size_t scan_lim = std::min<size_t>(NR1, 500);
            for (size_t i = 0; i < scan_lim; ++i) {
                i64 a = r1_vals[i];
                const R1Entry& ea = r1_entries[i];
                // a + b = x
                if (x > a) {
                    if (const uint16_t* ib = r1_map.find(x - a)) {
                        const R1Entry& eb = r1_entries[*ib];
                        out.push_back({ea.op, ea.ra, ea.rb, dest});
                        out.push_back({eb.op, eb.ra, eb.rb, tmp});
                        out.push_back({OP_ADD, dest, tmp, dest});
                        return true;
                    }
                }
                // a - b = x => b = a - x
                if (a > x) {
                    if (const uint16_t* ib = r1_map.find(a - x)) {
                        const R1Entry& eb = r1_entries[*ib];
                        out.push_back({ea.op, ea.ra, ea.rb, dest});
                        out.push_back({eb.op, eb.ra, eb.rb, tmp});
                        out.push_back({OP_SUB, dest, tmp, dest});
                        return true;
                    }
                }
                // a * b = x
                if (a > 1 && (x % a) == 0) {
                    if (const uint16_t* ib = r1_map.find(x / a)) {
                        const R1Entry& eb = r1_entries[*ib];
                        out.push_back({ea.op, ea.ra, ea.rb, dest});
                        out.push_back({eb.op, eb.ra, eb.rb, tmp});
                        out.push_back({OP_MUL, dest, tmp, dest});
                        return true;
                    }
                }
                // a / b = x => a = b * x (checked via b = a / x)
                if (a > x && (a % x) == 0) {
                    if (const uint16_t* ib = r1_map.find(a / x)) {
                        const R1Entry& eb = r1_entries[*ib];
                        out.push_back({ea.op, ea.ra, ea.rb, dest});
                        out.push_back({eb.op, eb.ra, eb.rb, tmp});
                        out.push_back({OP_DIV, dest, tmp, dest});
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // Fast cost <= 3 lookup (returns 0..3 or 99)
    int fast_cost_le3(i64 x) const {
        int c2 = fast_cost_le2(x);
        if (c2 <= 2) return c2;
        if (x < 1 || x > vl) return 99;
        const size_t P = pvals.size();
        for (size_t k = 0; k < P; ++k) {
            i64 c = pvals[k];
            if (x > c && r2_table.contains(x - c)) return 3;
            if (static_cast<i128>(x) + c <= vl && r2_table.contains(x + c)) return 3;
            if (c > x && r2_table.contains(c - x)) return 3;
            if (c > 1 && (x % c) == 0 && r2_table.contains(x / c)) return 3;
            if (c > 1 && static_cast<i128>(x) * c <= vl && r2_table.contains(x * c)) return 3;
        }
        const size_t scan_lim = std::min<size_t>(r1_vals.size(), 800);
        for (size_t i = 0; i < scan_lim; ++i) {
            i64 a = r1_vals[i];
            if (x > a && r1_map.find(x - a) != nullptr) return 3;
            if (a > x && r1_map.find(a - x) != nullptr) return 3;
            if (a > 1 && (x % a) == 0 && r1_map.find(x / a) != nullptr) return 3;
        }
        return 99;
    }

    // Quick cost estimate for greedy target ordering
    int quick_estimate_cost(i64 T) const {
        int c2 = fast_cost_le2(T);
        if (c2 <= 2) return c2;
        int best = bitlen64(T) + 4;
        const size_t P = pvals.size();
        for (size_t i = 0; i < P; ++i) {
            i64 pv = pvals[i];
            if (pv < 2) continue;
            i64 diff = (T > pv) ? (T - pv) : (pv - T);
            int cd = fast_cost_le2(diff);
            if (cd <= 2) best = std::min(best, cd + 1);
            if (T > pv) {
                i64 q = (T + pv / 2) / pv;
                if (q >= 2 && static_cast<i128>(q) * pv <= vl) {
                    i64 e = (T > q * pv) ? (T - q * pv) : (q * pv - T);
                    int cq = (q == 2) ? 0 : fast_cost_le2(q);
                    if (cq <= 2) {
                        if (e == 0) best = std::min(best, cq + 1);
                        else {
                            int ce = fast_cost_le2(e);
                            if (ce <= 2) best = std::min(best, cq + ce + 2);
                        }
                    }
                }
            }
        }
        return best;
    }

    // Verify a short candidate op sequence produces `target` in `dest` given `sim_regs`.
    bool verify_snippet(const std::vector<Instr>& ops, i64 target, uint8_t dest,
                        const i64 sim_regs[64], const uint8_t sim_def[64]) const {
        i64 r[64];
        uint8_t d[64];
        std::memcpy(r, sim_regs, sizeof(r));
        std::memcpy(d, sim_def, sizeof(d));
        for (const Instr& ins : ops) {
            if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return false;
            if (!d[ins.i] || !d[ins.j]) return false;
            i64 res = 0;
            if (!eval_op_safe(ins.op, r[ins.i], r[ins.j], vl, res)) return false;
            r[ins.d] = res;
            d[ins.d] = 1;
        }
        return d[dest] && r[dest] == target;
    }

    // Synthesize `target` into register `s0` without modifying any pool register.
    std::vector<Instr> find_best_ops_for_target(i64 target, const i64 sim_regs[64],
                                                const uint8_t sim_def[64],
                                                int custom_beam_w = -1) {
        ensure_tables();
        if (pool_map.find(target) != nullptr) return {};

        std::vector<Instr> best_ops;
        int best_cost = INF_COST;

        auto accept_cand = [&](std::vector<Instr>&& cand) {
            if (cand.empty() || static_cast<int>(cand.size()) >= best_cost) return;
            if (verify_snippet(cand, target, s0, sim_regs, sim_def)) {
                best_cost = static_cast<int>(cand.size());
                best_ops = std::move(cand);
            }
        };

        // 1. Cost 1 & 2 exact
        {
            std::vector<Instr> tmp;
            uint8_t out_r = s0;
            if (emit_le2(target, s0, out_r, tmp) && !tmp.empty()) {
                accept_cand(std::move(tmp));
                if (best_cost <= 2) return best_ops;
            }
        }

        // 2. Cost 3 exact (R2 op V, R1 op R1)
        {
            std::vector<Instr> tmp;
            if (try_emit_cost3(target, s0, s1, tmp)) {
                accept_cand(std::move(tmp));
                if (best_cost <= 3) return best_ops;
            }
        }

        // 2b. Unified M-in-R1 jump directly on target (3..6 ops for huge numbers!)
        if (best_cost > 4) {
            std::vector<Instr> tmp;
            if (try_r1_jump_emit(target, best_cost, tmp)) {
                accept_cand(std::move(tmp));
                if (best_cost <= 3) return best_ops;
            }
        }

        const size_t P = pvals.size();

        // 3. Direct pool-node links: P +- e (up to R3!), q*P +- e (up to R3!), (P +- e1)/d +- e2, and CF rational!
        for (size_t i = 0; i < P; ++i) {
            i64 pv = pvals[i];
            uint8_t rp = pregs[i];
            if (pv < 2) continue;

            // 3a. Additive P +- e (V, R1, R2, and R3!)
            i64 diff = (target > pv) ? (target - pv) : (pv - target);
            if (diff > 0) {
                int ce = fast_cost_le2(diff);
                if (ce + 1 < best_cost) {
                    std::vector<Instr> ops;
                    uint8_t re = s1;
                    if (emit_le2(diff, s1, re, ops)) {
                        ops.push_back({target > pv ? OP_ADD : OP_SUB, rp, re, s0});
                        accept_cand(std::move(ops));
                    }
                } else if (4 < best_cost) {
                    std::vector<Instr> ops;
                    if (try_emit_r2_op_v(diff, s1, ops)) {
                        ops.push_back({target > pv ? OP_ADD : OP_SUB, rp, s1, s0});
                        accept_cand(std::move(ops));
                    }
                }
            }

            // 3b. Multiplicative q*P +- e
            if (target >= pv) {
                i64 q0 = (target + pv / 2) / pv;
                for (i64 q = std::max<i64>(2, q0 - 1); q <= q0 + 1; ++q) {
                    i128 prod128 = static_cast<i128>(q) * pv;
                    if (prod128 > vl) continue;
                    i64 prod = static_cast<i64>(prod128);
                    i64 e = (target > prod) ? (target - prod) : (prod - target);
                    int cq = (q == 2) ? 0 : fast_cost_le2(q);
                    if (cq > 2) continue;
                    int ce = (e == 0) ? 0 : fast_cost_le2(e);
                    if (ce > 2) continue;
                    int tot = cq + 1 + (e > 0 ? ce + 1 : 0);
                    if (tot < best_cost) {
                        std::vector<Instr> ops;
                        if (q == 2) {
                            ops.push_back({OP_ADD, rp, rp, s0});
                        } else {
                            uint8_t rq = s0;
                            if (!emit_le2(q, s0, rq, ops)) continue;
                            ops.push_back({OP_MUL, rp, rq, s0});
                        }
                        if (e > 0) {
                            uint8_t re = s1;
                            if (!emit_le2(e, s1, re, ops)) continue;
                            ops.push_back({target > prod ? OP_ADD : OP_SUB, s0, re, s0});
                        }
                        accept_cand(std::move(ops));
                    }
                }
            }

            // 3c. Division (P +- e1)/d +- e2
            if (pv > target) {
                i64 d0 = (pv + target / 2) / target;
                for (i64 d = std::max<i64>(2, d0 - 1); d <= d0 + 1; ++d) {
                    int cd = fast_cost_le2(d);
                    if (cd > 2) continue;
                    // Order A: (P +- e1) / d == target
                    i128 dt128 = static_cast<i128>(d) * target;
                    if (dt128 <= vl) {
                        i64 dt = static_cast<i64>(dt128);
                        i64 e1 = (pv > dt) ? (pv - dt) : (dt - pv);
                        int ce1 = (e1 == 0) ? 0 : fast_cost_le2(e1);
                        if (ce1 <= 2 && cd + 1 + (e1 > 0 ? ce1 + 1 : 0) < best_cost) {
                            std::vector<Instr> ops;
                            uint8_t rnum = rp;
                            if (e1 > 0) {
                                uint8_t re1 = s1;
                                if (!emit_le2(e1, s1, re1, ops)) continue;
                                ops.push_back({dt > pv ? OP_ADD : OP_SUB, rp, re1, s0});
                                rnum = s0;
                            }
                            uint8_t rd = s1;
                            if (!emit_le2(d, s1, rd, ops)) continue;
                            ops.push_back({OP_DIV, rnum, rd, s0});
                            accept_cand(std::move(ops));
                        }
                    }
                    // Order B: (P / d) +- e2 == target
                    if ((pv % d) == 0) {
                        i64 q = pv / d;
                        i64 e2 = (target > q) ? (target - q) : (q - target);
                        int ce2 = (e2 == 0) ? 0 : fast_cost_le2(e2);
                        if (ce2 <= 2 && cd + 1 + (e2 > 0 ? ce2 + 1 : 0) < best_cost) {
                            std::vector<Instr> ops;
                            uint8_t rd = s1;
                            if (!emit_le2(d, s1, rd, ops)) continue;
                            ops.push_back({OP_DIV, rp, rd, s0});
                            if (e2 > 0) {
                                uint8_t re2 = s1;
                                if (!emit_le2(e2, s1, re2, ops)) continue;
                                ops.push_back({target > q ? OP_ADD : OP_SUB, s0, re2, s0});
                            }
                            accept_cand(std::move(ops));
                        }
                    }
                }
            }

            // 3d. Continued-Fraction rational link (p*P +- e)/q or ((P +- e1)/q)*p +- e2 (for large pool nodes)
            if (pv >= 100 && target >= 100 && best_cost > 4) {
                auto convs = get_cf_convergents(target, pv, 64);
                for (const auto& pq : convs) {
                    i64 pn = pq.first, qd = pq.second;
                    if (pn < 2 || qd < 2) continue;
                    int cp = (pn == 2) ? 0 : fast_cost_le2(pn);
                    int cq = fast_cost_le2(qd);
                    if (cp > 1 || cq > 1) continue;

                    // Multiply-first: (pn * pv +- e) / qd == target
                    i128 num128 = static_cast<i128>(pn) * pv;
                    i128 qT128 = static_cast<i128>(qd) * target;
                    if (num128 <= vl && qT128 <= vl) {
                        i64 num = static_cast<i64>(num128);
                        i64 qT = static_cast<i64>(qT128);
                        i64 e = (qT > num) ? (qT - num) : (num - qT);
                        int ce = (e == 0) ? 0 : fast_cost_le2(e);
                        if (ce <= 2 && cp + 1 + (e > 0 ? ce + 1 : 0) + cq + 1 < best_cost) {
                            std::vector<Instr> ops;
                            if (pn == 2) ops.push_back({OP_ADD, rp, rp, s0});
                            else {
                                uint8_t rpn = s0;
                                if (!emit_le2(pn, s0, rpn, ops)) continue;
                                ops.push_back({OP_MUL, rp, rpn, s0});
                            }
                            if (e > 0) {
                                uint8_t re = s1;
                                if (!emit_le2(e, s1, re, ops)) continue;
                                ops.push_back({qT > num ? OP_ADD : OP_SUB, s0, re, s0});
                            }
                            uint8_t rqd = s1;
                            if (!emit_le2(qd, s1, rqd, ops)) continue;
                            ops.push_back({OP_DIV, s0, rqd, s0});
                            accept_cand(std::move(ops));
                        }
                    }
                    // Divide-first: ((pv +- e1) / qd) * pn +- e2
                    i64 rem = pv % qd;
                    i64 e1_cands[2] = {-rem, rem == 0 ? 0 : (qd - rem)};
                    for (int ci = 0; ci < (rem == 0 ? 1 : 2); ++ci) {
                        i64 e1s = e1_cands[ci];
                        i128 adj128 = static_cast<i128>(pv) + e1s;
                        if (adj128 < qd || adj128 > vl) continue;
                        i64 qv = static_cast<i64>(adj128) / qd;
                        i128 base128 = static_cast<i128>(qv) * pn;
                        if (base128 > vl) continue;
                        i64 base = static_cast<i64>(base128);
                        i64 e2 = (target > base) ? (target - base) : (base - target);
                        int ce1 = (e1s == 0) ? 0 : fast_cost_le2(std::llabs(e1s));
                        int ce2 = (e2 == 0) ? 0 : fast_cost_le2(e2);
                        if (ce1 > 1 || ce2 > 2) continue;
                        int tot = (e1s != 0 ? ce1 + 1 : 0) + cq + 1 + cp + 1 + (e2 > 0 ? ce2 + 1 : 0);
                        if (tot < best_cost) {
                            std::vector<Instr> ops;
                            uint8_t rsrc = rp;
                            if (e1s != 0) {
                                uint8_t re1 = s1;
                                if (!emit_le2(std::llabs(e1s), s1, re1, ops)) continue;
                                ops.push_back({e1s > 0 ? OP_ADD : OP_SUB, rp, re1, s0});
                                rsrc = s0;
                            }
                            uint8_t rqd = s1;
                            if (!emit_le2(qd, s1, rqd, ops)) continue;
                            ops.push_back({OP_DIV, rsrc, rqd, s0});
                            if (pn == 2) ops.push_back({OP_ADD, s0, s0, s0});
                            else {
                                uint8_t rpn = s1;
                                if (!emit_le2(pn, s1, rpn, ops)) continue;
                                ops.push_back({OP_MUL, s0, rpn, s0});
                            }
                            if (e2 > 0) {
                                uint8_t re2 = s1;
                                if (!emit_le2(e2, s1, re2, ops)) continue;
                                ops.push_back({target > base ? OP_ADD : OP_SUB, s0, re2, s0});
                            }
                            accept_cand(std::move(ops));
                        }
                    }
                }
            }
        }

        // 4. Live 2-pool-node linear combinations: a*P1 +- b*P2 +- e (1 <= a, b <= 8) for large pool nodes
        if (best_cost > 3) {
            std::vector<size_t> big_slots;
            big_slots.reserve(P);
            for (size_t i = 0; i < P; ++i) {
                if (pvals[i] >= 100) big_slots.push_back(i);
            }
            if (big_slots.size() >= 2 && big_slots.size() <= 36) {
                // Precompute cheap multipliers a in [1..8] with cost <= 1
                int mult_cost[9];
                for (int a = 1; a <= 8; ++a) {
                    if (a == 1) mult_cost[a] = 0;
                    else if (a == 2) mult_cost[a] = 1;
                    else {
                        int cm = fast_cost_le2(a);
                        mult_cost[a] = (cm <= 1) ? (cm + 1) : 99;
                    }
                }
                const size_t NB = big_slots.size();
                static constexpr int LIN_COEFFS[7] = {1, 2, 3, 4, 5, 6, 8};
                for (size_t ii = 0; ii < NB; ++ii) {
                    size_t si = big_slots[ii];
                    i64 pi = pvals[si];
                    uint8_t rpi = pregs[si];
                    for (size_t jj = ii + 1; jj < NB; ++jj) {
                        size_t sj = big_slots[jj];
                        i64 pj = pvals[sj];
                        // Scale filter: skip pairs that cannot possibly combine within 8x of target!
                        i128 max_sum = 8 * (static_cast<i128>(pi) + pj);
                        if (max_sum < static_cast<i128>(target) / 2) continue;
                        if (std::min(pi, pj) > static_cast<i128>(target) * 9) continue;
                        uint8_t rpj = pregs[sj];
                        for (int a : LIN_COEFFS) {
                            if (mult_cost[a] > 2) continue;
                            i128 api128 = static_cast<i128>(a) * pi;
                            if (api128 > vl) break;
                            i64 api = static_cast<i64>(api128);
                            for (int b : LIN_COEFFS) {
                                if (mult_cost[b] > 2) continue;
                                i128 bpj128 = static_cast<i128>(b) * pj;
                                if (bpj128 > vl) break;
                                i64 bpj = static_cast<i64>(bpj128);
                                int base_c = mult_cost[a] + mult_cost[b] + 1;
                                if (base_c >= best_cost) continue;

                                // Check api + bpj, api - bpj, bpj - api
                                i64 combs[3] = {
                                    (static_cast<i128>(api) + bpj <= vl) ? (api + bpj) : -1,
                                    (api > bpj) ? (api - bpj) : -1,
                                    (bpj > api) ? (bpj - api) : -1
                                };
                                uint8_t comb_op[3] = {OP_ADD, OP_SUB, OP_SUB};
                                bool swap_ab[3] = {false, false, true};
                                for (int ci = 0; ci < 3; ++ci) {
                                    i64 cv = combs[ci];
                                    if (cv < 1) continue;
                                    i64 e = (target > cv) ? (target - cv) : (cv - target);
                                    int ce = (e == 0) ? 0 : fast_cost_le2(e);
                                    if (ce > 2) continue;
                                    int tot = base_c + (e > 0 ? ce + 1 : 0);
                                    if (tot >= best_cost) continue;

                                    std::vector<Instr> ops;
                                    uint8_t ra_res = rpi;
                                    if (a == 2) {
                                        ops.push_back({OP_ADD, rpi, rpi, s0});
                                        ra_res = s0;
                                    } else if (a > 2) {
                                        uint8_t rma = s0;
                                        if (!emit_le2(a, s0, rma, ops)) continue;
                                        ops.push_back({OP_MUL, rpi, rma, s0});
                                        ra_res = s0;
                                    }
                                    uint8_t rb_res = rpj;
                                    if (b == 2) {
                                        ops.push_back({OP_ADD, rpj, rpj, s1});
                                        rb_res = s1;
                                    } else if (b > 2) {
                                        uint8_t rmb = s1;
                                        if (!emit_le2(b, s1, rmb, ops)) continue;
                                        ops.push_back({OP_MUL, rpj, rmb, s1});
                                        rb_res = s1;
                                    }
                                    if (swap_ab[ci]) ops.push_back({comb_op[ci], rb_res, ra_res, s0});
                                    else ops.push_back({comb_op[ci], ra_res, rb_res, s0});
                                    if (e > 0) {
                                        uint8_t re = s1;
                                        if (!emit_le2(e, s1, re, ops)) continue;
                                        ops.push_back({target > cv ? OP_ADD : OP_SUB, s0, re, s0});
                                    }
                                    accept_cand(std::move(ops));
                                }
                            }
                        }
                    }
                }
            }
        }

        // 5. Pollard's Rho Factor-Guided MITM jumps (A in V/R1/R2, B in V/R1/R2/R3)
        if (best_cost > 4 && target >= 100) {
            FactorCache& fc = get_thread_factor_cache();
            std::vector<i64> divs;
            std::vector<u64> tmp_d;
            auto try_factor_n = [&](i64 N, int shift_kind, uint8_t shift_reg, int shift_ops) {
                if (N < 4 || N > vl || shift_ops + 3 >= best_cost) return;
                const PrimePowerList& pp = fc.factorize(static_cast<u64>(N), 6000);
                enumerate_divisors_from_pp_into(static_cast<u64>(N), pp, divs, tmp_d, 160);
                for (i64 A : divs) {
                    if (A <= 1 || A >= N) continue;
                    i64 B = N / A;
                    if (A > B) continue;
                    int ca = fast_cost_le2(A);
                    if (ca > 2) continue;
                    int cb = fast_cost_le2(B);
                    if (cb <= 2 && ca + cb + 1 + shift_ops < best_cost) {
                        std::vector<Instr> ops;
                        uint8_t ra = s0, rb = s1;
                        if (!emit_le2(A, s0, ra, ops)) continue;
                        if (!emit_le2(B, s1, rb, ops)) continue;
                        ops.push_back({OP_MUL, ra, rb, s0});
                        if (shift_kind == 1) ops.push_back({OP_ADD, s0, shift_reg, s0});
                        else if (shift_kind == 2) ops.push_back({OP_SUB, s0, shift_reg, s0});
                        else if (shift_kind == 3) ops.push_back({OP_DIV, s0, shift_reg, s0});
                        accept_cand(std::move(ops));
                    } else if (cb > 2 && ca + 4 + shift_ops < best_cost) {
                        std::vector<Instr> ops_b;
                        if (try_emit_cost3(B, s1, s2, ops_b)) {
                            std::vector<Instr> ops;
                            uint8_t ra = s0;
                            if (!emit_le2(A, s0, ra, ops)) continue;
                            ops.insert(ops.end(), ops_b.begin(), ops_b.end());
                            ops.push_back({OP_MUL, ra, s1, s0});
                            if (shift_kind == 1) ops.push_back({OP_ADD, s0, shift_reg, s0});
                            else if (shift_kind == 2) ops.push_back({OP_SUB, s0, shift_reg, s0});
                            else if (shift_kind == 3) ops.push_back({OP_DIV, s0, shift_reg, s0});
                            accept_cand(std::move(ops));
                        }
                    }
                }
            };
            try_factor_n(target, 0, 0, 0);
            // Try top small pool offsets T +- v and T * d <= vl
            size_t tried_v = 0;
            for (size_t k = 0; k < P && tried_v < 6; ++k) {
                i64 v = pvals[k];
                if (v > 32) continue;
                ++tried_v;
                if (target > v + 3) try_factor_n(target - v, 1, pregs[k], 1);
                if (static_cast<i128>(target) + v <= vl) try_factor_n(target + v, 2, pregs[k], 1);
                if (v >= 2 && v <= 12 && static_cast<i128>(target) * v <= vl)
                    try_factor_n(target * v, 3, pregs[k], 1);
            }
        }

        // 6. Backward Beam Search (using V, R1, R2, TwoOp, ThreeOp, x*d<=vl)
        if (best_cost > 4) {
            const int eff_bw = (custom_beam_w > 0) ? custom_beam_w : beam_w;
            const int lim_cost = std::min(max_cost, best_cost - 1);

            struct BeamNode {
                i64 val;
                int32_t parent;
                uint8_t kind;  // 0=root, 1=add_v, 2=sub_v, 3=mul_v, 4=div_v, 5=mul_v_add_v,
                               // 6=mul_v_sub_v, 7=mul_v_add_r1, 8=mul_v_sub_r1, 9=add_r1, 10=sub_r1,
                               // 11=mul_r1, 12=rsub_v
                uint8_t r_m;
                uint8_t r_a;
                uint16_t r1_idx;
                uint8_t cost;
            };

            std::vector<std::vector<int32_t>> buckets(lim_cost + 1);
            std::vector<BeamNode> nodes;
            nodes.reserve(static_cast<size_t>(eff_bw) * 10);
            nodes.push_back({target, -1, 0, 0, 0, 0, 0});
            buckets[0].push_back(0);
            beam_seen.clear();
            beam_seen.insert(target);

            int best_goal_node = -1;
            int best_goal_leaf_cost = INF_COST;
            int best_goal_total = best_cost;
            std::vector<Instr> best_goal_leaf_ops;

            auto check_leaf = [&](int32_t ni, i64 x, int g) {
                int lc = fast_cost_le2(x);
                if (lc <= 2 && g + lc < best_goal_total) {
                    best_goal_total = g + lc;
                    best_goal_node = ni;
                    best_goal_leaf_cost = lc;
                    best_goal_leaf_ops.clear();
                }
            };
            check_leaf(0, target, 0);

            auto push_child = [&](i64 nv, int32_t par, uint8_t kind, uint8_t rm, uint8_t ra,
                                  uint16_t r1i, int nc) {
                if (nv < 1 || nv > vl || nc >= best_goal_total || nc > lim_cost) return;
                if (!beam_seen.insert(nv)) return;
                int32_t ni = static_cast<int32_t>(nodes.size());
                nodes.push_back({nv, par, kind, rm, ra, r1i, static_cast<uint8_t>(nc)});
                buckets[nc].push_back(ni);
                check_leaf(ni, nv, nc);
            };

            // Pre-seed beam with near-multiple residuals |target - q*P| (crushes noisy shared targets like 3*P + 25194!)
            for (size_t i = 0; i < P; ++i) {
                i64 pv = pvals[i];
                if (pv < 1000) continue;
                uint8_t rp = pregs[i];
                // Case 1: target = q * P +- e (2 <= q <= 64)
                if (target > pv) {
                    i64 q0 = (target + pv / 2) / pv;
                    if (q0 >= 2 && q0 <= 64) {
                        for (i64 q = std::max<i64>(2, q0 - 1); q <= q0 + 1; ++q) {
                            i128 qp128 = static_cast<i128>(q) * pv;
                            if (qp128 > vl) continue;
                            i64 qp = static_cast<i64>(qp128);
                            i64 e = (target > qp) ? (target - qp) : (qp - target);
                            if (e == 0 || e >= target / 4) continue;
                            int cq = (q == 2) ? 0 : fast_cost_le2(q);
                            if (cq <= 1) {
                                // kind 9: target = q*P + e, kind 10: target = q*P - e
                                // store q in r1_idx (q <= 64) and rp in r_m
                                push_child(e, 0, (target > qp) ? 9 : 10, rp, 0,
                                           static_cast<uint16_t>(q), cq + 2);
                            }
                        }
                    }
                }
                // Case 2: target = P - e (already in g=1? No! 1-op loop only did x-v when x>v, NOT v-x when v>x!)
                if (pv > target) {
                    i64 e = pv - target;
                    if (e > 0 && e < target) {
                        // kind 12: par = r_m - val
                        push_child(e, 0, 12, rp, 0, 0, 1);
                    }
                }
            }

            for (int g = 0; g < lim_cost && g < best_goal_total; ++g) {
                auto& layer = buckets[g];
                if (layer.empty()) continue;
                if (static_cast<int>(layer.size()) > eff_bw) {
                    std::nth_element(layer.begin(), layer.begin() + eff_bw, layer.end(),
                                     [&](int32_t a, int32_t b) { return nodes[a].val < nodes[b].val; });
                    layer.resize(eff_bw);
                }

                // Check fast R3 leaf terminals and Unified M-in-R1 jumps on top smallest nodes of this layer!
                if (g >= 1 && g + 3 < best_goal_total) {
                    size_t top_k = std::min<size_t>(layer.size(), 28);
                    std::partial_sort(layer.begin(), layer.begin() + top_k, layer.end(),
                                      [&](int32_t a, int32_t b) { return nodes[a].val < nodes[b].val; });
                    for (size_t ti = 0; ti < top_k; ++ti) {
                        int32_t ni = layer[ti];
                        i64 xv = nodes[ni].val;
                        if (g + 3 < best_goal_total) {
                            std::vector<Instr> lops;
                            if (try_emit_r2_op_v(xv, s0, lops)) {
                                best_goal_total = g + 3;
                                best_goal_node = ni;
                                best_goal_leaf_cost = 3;
                                best_goal_leaf_ops = std::move(lops);
                            }
                        }
                        if (g <= 3 && ti < 8 && g + 4 < best_goal_total) {
                            std::vector<Instr> jops;
                            if (try_r1_jump_emit(xv, best_goal_total - g, jops)) {
                                int lc = static_cast<int>(jops.size());
                                if (g + lc < best_goal_total) {
                                    best_goal_total = g + lc;
                                    best_goal_node = ni;
                                    best_goal_leaf_cost = lc;
                                    best_goal_leaf_ops = std::move(jops);
                                }
                            }
                        }
                    }
                }

                for (int32_t ni : layer) {
                    const i64 x = nodes[ni].val;
                    if (g + 1 >= best_goal_total) break;

                    // 1-op backward steps from pool values
                    for (size_t i = 0; i < P; ++i) {
                        i64 v = pvals[i];
                        uint8_t rv = pregs[i];
                        if (x > v) push_child(x - v, ni, 1, rv, 0, 0, g + 1);
                        if (static_cast<i128>(x) + v <= vl) push_child(x + v, ni, 2, rv, 0, 0, g + 1);
                        if (v > 1 && (x % v) == 0) push_child(x / v, ni, 3, rv, 0, 0, g + 1);
                        if (v > 1 && v <= 64 && static_cast<i128>(x) * v <= vl)
                            push_child(x * v, ni, 4, rv, 0, 0, g + 1);
                    }

                    // 2-op backward steps: x = q*m + r or x = q*m - r (m, r in V)
                    if (g + 2 < best_goal_total) {
                        for (size_t mi = 0; mi < P; ++mi) {
                            i64 m = pvals[mi];
                            if (m < 2) continue;
                            i64 q = 0, rem = 0;
                            fdivs[mi].divmod(x, q, rem);
                            // x = q*m + r => r % m == rem
                            uint64_t m_plus = two_plus.find_mask(static_cast<uint8_t>(mi), rem);
                            while (m_plus) {
                                int ri = __builtin_ctzll(m_plus);
                                m_plus &= (m_plus - 1);
                                i64 r = pvals[ri];
                                if (x > r) {
                                    i64 nq = (x - r) / m;
                                    if (nq >= 1) push_child(nq, ni, 5, pregs[mi], pregs[ri], 0, g + 2);
                                }
                            }
                            // x = q*m - r => (-r) % m == rem
                            uint64_t m_minus = two_minus.find_mask(static_cast<uint8_t>(mi), rem);
                            while (m_minus) {
                                int ri = __builtin_ctzll(m_minus);
                                m_minus &= (m_minus - 1);
                                i64 r = pvals[ri];
                                if (static_cast<i128>(x) + r <= vl) {
                                    i64 nq = (x + r) / m;
                                    if (nq >= 1) push_child(nq, ni, 6, pregs[mi], pregs[ri], 0, g + 2);
                                }
                            }
                        }
                    }

                    // 3-op backward steps: x = q*m +- r1 (m in V, r1 in R1)
                    if (g + 3 < best_goal_total && x >= 16) {
                        for (size_t mi = 0; mi < P; ++mi) {
                            i64 m = pvals[mi];
                            if (m < 4 || m > MEDIUM_ANCHOR_MAX) continue;
                            i64 q = 0, rem = 0;
                            fdivs[mi].divmod(x, q, rem);
                            if (const auto* sp = three_plus.find(static_cast<uint8_t>(mi), rem)) {
                                uint16_t idxs[2] = {sp->idx0, sp->idx1};
                                for (int k = 0; k < 2; ++k) {
                                    if (idxs[k] == 0xFFFF) continue;
                                    i64 r1v = r1_vals[idxs[k]];
                                    if (x > r1v) {
                                        i64 nq = (x - r1v) / m;
                                        if (nq >= 1) push_child(nq, ni, 7, pregs[mi], 0, idxs[k], g + 3);
                                    }
                                }
                            }
                            if (const auto* sm = three_minus.find(static_cast<uint8_t>(mi), rem)) {
                                uint16_t idxs[2] = {sm->idx0, sm->idx1};
                                for (int k = 0; k < 2; ++k) {
                                    if (idxs[k] == 0xFFFF) continue;
                                    i64 r1v = r1_vals[idxs[k]];
                                    if (static_cast<i128>(x) + r1v <= vl) {
                                        i64 nq = (x + r1v) / m;
                                        if (nq >= 1) push_child(nq, ni, 8, pregs[mi], 0, idxs[k], g + 3);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (best_goal_node >= 0 && best_goal_total < best_cost) {
                // Reconstruct forward from leaf node to root
                std::vector<int32_t> chain;
                for (int32_t c = best_goal_node; c >= 0; c = nodes[c].parent) chain.push_back(c);
                std::vector<Instr> ops;
                uint8_t cur_r = s0;
                bool leaf_ok = false;
                if (!best_goal_leaf_ops.empty()) {
                    ops = best_goal_leaf_ops;
                    cur_r = s0;
                    leaf_ok = true;
                } else {
                    leaf_ok = emit_le2(nodes[chain[0]].val, s0, cur_r, ops);
                }
                if (leaf_ok) {
                    for (size_t k = 0; k + 1 < chain.size(); ++k) {
                        const BeamNode& bn = nodes[chain[k]];
                        uint8_t src = cur_r;
                        if (bn.kind == 1) {  // par = val + v
                            ops.push_back({OP_ADD, src, bn.r_m, s0});
                        } else if (bn.kind == 2) {  // par = val - v
                            ops.push_back({OP_SUB, src, bn.r_m, s0});
                        } else if (bn.kind == 3) {  // par = val * v
                            ops.push_back({OP_MUL, src, bn.r_m, s0});
                        } else if (bn.kind == 4) {  // par = val / v
                            ops.push_back({OP_DIV, src, bn.r_m, s0});
                        } else if (bn.kind == 5) {  // par = val * m + r
                            ops.push_back({OP_MUL, src, bn.r_m, s0});
                            ops.push_back({OP_ADD, s0, bn.r_a, s0});
                        } else if (bn.kind == 6) {  // par = val * m - r
                            ops.push_back({OP_MUL, src, bn.r_m, s0});
                            ops.push_back({OP_SUB, s0, bn.r_a, s0});
                        } else if (bn.kind == 7) {  // par = val * m + r1
                            const R1Entry& e1 = r1_entries[bn.r1_idx];
                            ops.push_back({OP_MUL, src, bn.r_m, s0});
                            ops.push_back({e1.op, e1.ra, e1.rb, s1});
                            ops.push_back({OP_ADD, s0, s1, s0});
                        } else if (bn.kind == 8) {  // par = val * m - r1
                            const R1Entry& e1 = r1_entries[bn.r1_idx];
                            ops.push_back({OP_MUL, src, bn.r_m, s0});
                            ops.push_back({e1.op, e1.ra, e1.rb, s1});
                            ops.push_back({OP_SUB, s0, s1, s0});
                        } else if (bn.kind == 9 || bn.kind == 10) {  // par = q * r_m +- val (q in r1_idx)
                            i64 q = bn.r1_idx;
                            if (q == 2) {
                                ops.push_back({OP_ADD, bn.r_m, bn.r_m, s1});
                            } else {
                                uint8_t rq = s1;
                                if (!emit_le2(q, s1, rq, ops)) break;
                                ops.push_back({OP_MUL, bn.r_m, rq, s1});
                            }
                            ops.push_back({bn.kind == 9 ? OP_ADD : OP_SUB, s1, src, s0});
                        } else if (bn.kind == 12) {  // par = r_m - val
                            ops.push_back({OP_SUB, bn.r_m, src, s0});
                        }
                        cur_r = s0;
                    }
                    accept_cand(std::move(ops));
                }
            }
        }

        // 7. Guaranteed fallback via binary construction using 1 in pool (never fails!)
        if (best_ops.empty()) {
            const uint8_t* r1p = pool_map.find(1LL);
            if (r1p != nullptr) {
                uint8_t rone = *r1p;
                std::vector<Instr> ops;
                if (target == 1) {
                    return {};
                }
                int msb = 63 - __builtin_clzll(static_cast<u64>(target));
                ops.push_back({OP_ADD, rone, rone, s0});
                if ((target >> (msb - 1)) & 1LL) ops.push_back({OP_ADD, s0, rone, s0});
                for (int b = msb - 2; b >= 0; --b) {
                    ops.push_back({OP_ADD, s0, s0, s0});
                    if ((target >> b) & 1LL) ops.push_back({OP_ADD, s0, rone, s0});
                }
                accept_cand(std::move(ops));
            }
        }

        return best_ops;
    }

    // Choose a non-pinned, non-read victim pool slot to evict for `new_val`.
    int choose_victim_slot(i64 new_val, bool new_is_hub, int cur_step,
                           const int last_read_in_ops[64], const bool slot_claimed[64],
                           const std::vector<i64>& rem_targets) const {
        int best_slot = -1;
        int64_t best_keep = std::numeric_limits<int64_t>::max();
        for (size_t sl = 0; sl < pvals.size(); ++sl) {
            if (slot_claimed[sl]) continue;
            uint8_t r = pregs[sl];
            if (pinned_reg[r]) continue;
            if (last_read_in_ops[r] >= cur_step) continue;
            i64 pv = pvals[sl];
            if (pv == 1) continue;  // Always protect 1!

            int64_t keep = 0;
            if (p_is_seed[sl] && pv <= 64) keep += 3000;
            if (p_is_hub[sl]) keep += 4000;
            if (pv >= 2 && pv <= MEDIUM_ANCHOR_MAX) keep += 1600;
            keep += static_cast<int64_t>(std::min<uint32_t>(p_use_count[sl], 30)) * 50;

            // Bonus if close to or divides or near-multiples a remaining target
            for (i64 T : rem_targets) {
                i64 diff = (T > pv) ? (T - pv) : (pv - T);
                if (diff <= 50000LL) keep += 1200;
                else if (pv >= 100 && T > pv) {
                    i64 q = (T + pv / 2) / pv;
                    if (q >= 2 && q <= 64 && std::llabs(T - q * pv) <= 50000LL) keep += 900;
                    else if ((T % pv) <= 64) keep += 500;
                }
            }
            uint32_t age = (clock_tick >= p_last_used[sl]) ? (clock_tick - p_last_used[sl]) : 0;
            keep -= static_cast<int64_t>(std::min<uint32_t>(age, 50)) * 12;

            if (keep < best_keep) {
                best_keep = keep;
                best_slot = static_cast<int>(sl);
            }
        }
        // Only refuse eviction for non-target/non-hub large intermediates when every slot is valuable
        if (!new_is_hub && best_slot >= 0 && best_keep > 3500 && new_val > MEDIUM_ANCHOR_MAX) {
            return -1;
        }
        return best_slot;
    }

    // Commit a verified op snippet (ending in s0 == val) into `prog`, harvesting `val` (and useful
    // intermediates) into the pool via forward register renaming, returning the register holding `val`
    // (or `s0` if not kept in pool). Respects `pinned_reg`!
    uint8_t commit_snippet(const std::vector<Instr>& raw_ops, i64 val, bool is_hub, bool force_keep,
                           const std::vector<i64>& rem_targets,
                           i64 sim_regs[64], uint8_t sim_def[64],
                           std::vector<Instr>& prog) {
        if (raw_ops.empty()) {
            if (const uint8_t* pr = pool_map.find(val)) return *pr;
            return s0;
        }
        const size_t L = raw_ops.size();
        i64 tmp_r[64];
        std::memcpy(tmp_r, sim_regs, sizeof(tmp_r));
        std::vector<i64> step_vals(L, 0);
        int last_read[64];
        for (int r = 0; r < 64; ++r) last_read[r] = -1;
        for (size_t k = 0; k < L; ++k) {
            last_read[raw_ops[k].i] = static_cast<int>(k);
            last_read[raw_ops[k].j] = static_cast<int>(k);
            eval_op_safe(raw_ops[k].op, tmp_r[raw_ops[k].i], tmp_r[raw_ops[k].j], vl, step_vals[k]);
            tmp_r[raw_ops[k].d] = step_vals[k];
        }

        ++clock_tick;
        for (size_t k = 0; k < L; ++k) {
            int si = reg_to_slot[raw_ops[k].i];
            int sj = reg_to_slot[raw_ops[k].j];
            if (si >= 0) {
                p_last_used[si] = clock_tick;
                ++p_use_count[si];
            }
            if (sj >= 0 && sj != si) {
                p_last_used[sj] = clock_tick;
                ++p_use_count[sj];
            }
        }

        std::vector<uint8_t> dest_reg(L);
        for (size_t k = 0; k < L; ++k) dest_reg[k] = raw_ops[k].d;

        struct Act {
            size_t step;
            i64 v;
            uint8_t reg;
            bool is_new;
            bool hub;
        };
        std::vector<Act> acts;
        bool slot_claimed[64];
        std::memset(slot_claimed, 0, sizeof(slot_claimed));
        std::vector<i64> harvested;

        auto have_val = [&](i64 v) -> bool {
            if (pool_map.find(v) != nullptr) return true;
            for (i64 hv : harvested)
                if (hv == v) return true;
            return false;
        };

        // Always try to harvest final step L-1 first, then medium intermediates, then large intermediates!
        std::vector<size_t> cands;
        cands.push_back(L - 1);
        for (size_t k = 0; k + 1 < L; ++k) {
            if (step_vals[k] >= 2 && step_vals[k] <= MEDIUM_ANCHOR_MAX) cands.push_back(k);
        }
        for (size_t k = L - 1; k > 0; --k) {
            size_t idx = k - 1;
            if (step_vals[idx] > MEDIUM_ANCHOR_MAX) cands.push_back(idx);
        }

        for (size_t k : cands) {
            i64 v = step_vals[k];
            if (v < 2 || have_val(v)) continue;
            bool is_final = (k == L - 1);
            bool hub_flag = is_final && is_hub;
            bool must_keep = is_final && (force_keep || true);
            if (!free_pool_regs.empty()) {
                uint8_t nr = free_pool_regs.back();
                free_pool_regs.pop_back();
                dest_reg[k] = nr;
                harvested.push_back(v);
                acts.push_back({k, v, nr, true, hub_flag});
            } else if (is_final || v <= MEDIUM_ANCHOR_MAX) {
                int vic = choose_victim_slot(v, hub_flag || must_keep, static_cast<int>(k),
                                             last_read, slot_claimed, rem_targets);
                if (vic >= 0) {
                    slot_claimed[vic] = true;
                    uint8_t vr = pregs[vic];
                    dest_reg[k] = vr;
                    harvested.push_back(v);
                    acts.push_back({k, v, vr, false, hub_flag});
                }
            }
        }

        // Forward rename raw_ops -> rewritten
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

        // Verify rewritten exactly matches step_vals and all acts
        bool ok = true;
        {
            i64 cr[64];
            uint8_t cd[64];
            std::memcpy(cr, sim_regs, sizeof(cr));
            std::memcpy(cd, sim_def, sizeof(cd));
            for (size_t k = 0; k < L; ++k) {
                const Instr& ins = rewritten[k];
                if (!cd[ins.i] || !cd[ins.j]) {
                    ok = false;
                    break;
                }
                i64 rv = 0;
                if (!eval_op_safe(ins.op, cr[ins.i], cr[ins.j], vl, rv) || rv != step_vals[k]) {
                    ok = false;
                    break;
                }
                cr[ins.d] = rv;
                cd[ins.d] = 1;
            }
            if (ok) {
                for (const auto& a : acts) {
                    if (cr[a.reg] != a.v) {
                        ok = false;
                        break;
                    }
                }
            }
        }

        if (!ok) {
            for (auto it = acts.rbegin(); it != acts.rend(); ++it) {
                if (it->is_new) free_pool_regs.push_back(it->reg);
            }
            for (const Instr& ins : raw_ops) {
                prog.push_back(ins);
                i64 rv = 0;
                eval_op_safe(ins.op, sim_regs[ins.i], sim_regs[ins.j], vl, rv);
                sim_regs[ins.d] = rv;
                sim_def[ins.d] = 1;
            }
            return s0;
        }

        for (const Instr& ins : rewritten) {
            prog.push_back(ins);
            i64 rv = 0;
            eval_op_safe(ins.op, sim_regs[ins.i], sim_regs[ins.j], vl, rv);
            sim_regs[ins.d] = rv;
            sim_def[ins.d] = 1;
        }
        for (const auto& a : acts) {
            register_value_in_pool(a.v, a.reg, a.hub);
        }
        return dest_reg[L - 1];
    }
};

// ---------- Shared Discovered Structural Hubs (passed from Engines A & B to Engine C) ----------

struct StructuralHub {
    i64 val = 0;
    int score = 0;
    std::vector<size_t> cluster_targets;  // indices into uncovered_sorted
};

// ---------- ENGINE A: Global Multiplicative Exponent-Vector CSE + Factor DAG ----------

static constexpr u64 PREFILTER_PRIMES[25] = {
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41,
    43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97
};

static double estimate_factor_cost(const PrimePowerList& pp, i64 shift_abs) {
    double c = (shift_abs == 0) ? 0.0 : (shift_abs <= 16 ? 1.2 : 2.2);
    int total_exp = 0;
    for (const auto& kv : pp) {
        u64 p = kv.first;
        int e = kv.second;
        total_exp += e;
        if (p <= 32) c += 0.35;
        else if (p <= 128) c += 1.0;
        else if (p <= 1000) c += 2.2;
        else if (p <= 100000) c += 4.5;
        else c += 1.25 * static_cast<double>(bitlen64(static_cast<i64>(p)));
        // Power reuse bonus (squaring is log2(e))
        if (e >= 2) c -= 0.35 * static_cast<double>(e - 1);
    }
    if (total_exp > 1) c += static_cast<double>(total_exp - 1);
    return c;
}

struct DagNode {
    i64 val = 0;
    uint8_t op = OP_MUL;  // OP_MUL or OP_DIV for internal; 0xFF = leaf
    int left = -1;
    int right = -1;
};

static std::vector<Instr> run_engine_a_variant(const Puzzle& p, const std::vector<i64>& uncovered,
                                               bool allow_shift,
                                               std::vector<StructuralHub>& out_hubs,
                                               std::vector<std::pair<i64, int>>& out_fav_primes) {
    const size_t M = uncovered.size();
    const i64 vl = p.value_limit;
    if (M == 0 || p.registers < 6) return {};

    FactorCache& fc = get_thread_factor_cache();

    // 1. Choose best core_i = T_i + d_i (|d_i| <= 64 if allow_shift) for every uncovered target.
    std::vector<i64> core_val(M, 0);
    std::vector<i64> shift_val(M, 0);  // T_i = core_i + shift_val[i]
    std::vector<PrimePowerList> core_pp(M);

    for (size_t i = 0; i < M; ++i) {
        i64 T = uncovered[i];
        if (T <= 1) {
            core_val[i] = T;
            shift_val[i] = 0;
            continue;
        }
        PrimePowerList best_pp = fc.factorize(static_cast<u64>(T), 10000);
        i64 best_core = T;
        i64 best_shift = 0;
        double best_sc = estimate_factor_cost(best_pp, 0);
        u64 best_mp = best_pp.empty() ? 1ULL : best_pp.back().first;

        if (allow_shift && best_mp > 100 && T > 64) {
            for (int d = 1; d <= 64; ++d) {
                i64 cands[2] = {T - d, (static_cast<i128>(T) + d <= vl) ? (T + d) : -1};
                i64 shifts[2] = {d, -d};
                for (int s = 0; s < 2; ++s) {
                    i64 c = cands[s];
                    if (c < 4) continue;
                    // Quick small-prime trial strip to avoid calling Pollard's Rho on non-smooth shifts
                    u64 rem = static_cast<u64>(c);
                    for (u64 sp : PREFILTER_PRIMES) {
                        if (sp * sp > rem) break;
                        while ((rem % sp) == 0) rem /= sp;
                    }
                    if (rem < best_mp || rem <= 200000ULL) {
                        const PrimePowerList& cpp = fc.factorize(static_cast<u64>(c), 1800);
                        double sc = estimate_factor_cost(cpp, d);
                        if (sc + 0.15 < best_sc) {
                            best_sc = sc;
                            best_core = c;
                            best_shift = shifts[s];
                            best_pp = cpp;
                            best_mp = cpp.empty() ? 1ULL : cpp.back().first;
                        }
                    }
                }
            }
        }
        core_val[i] = best_core;
        shift_val[i] = best_shift;
        core_pp[i] = std::move(best_pp);
    }

    // 2. Pairwise GCD splitting of any unfactored/large cofactors (> 10000) across cores!
    {
        std::vector<u64> large_f;
        for (size_t i = 0; i < M; ++i) {
            for (const auto& kv : core_pp[i]) {
                if (kv.first > 10000ULL) large_f.push_back(kv.first);
            }
        }
        std::sort(large_f.begin(), large_f.end());
        large_f.erase(std::unique(large_f.begin(), large_f.end()), large_f.end());
        std::vector<u64> splitters;
        for (size_t a = 0; a < large_f.size(); ++a) {
            for (size_t b = a + 1; b < large_f.size(); ++b) {
                u64 g = fast_ugcd(large_f[a], large_f[b]);
                if (g > 1 && g < large_f[a] && g < large_f[b]) splitters.push_back(g);
            }
        }
        if (!splitters.empty()) {
            for (size_t i = 0; i < M; ++i) {
                bool changed = false;
                std::map<u64, int> mf;
                for (const auto& kv : core_pp[i]) {
                    u64 f = kv.first;
                    int e = kv.second;
                    bool did = false;
                    for (u64 sp : splitters) {
                        if (f > sp && (f % sp) == 0) {
                            mf[sp] += e;
                            mf[f / sp] += e;
                            did = true;
                            changed = true;
                            break;
                        }
                    }
                    if (!did) mf[f] += e;
                }
                if (changed) {
                    core_pp[i].clear();
                    for (const auto& kv : mf) {
                        core_pp[i].push_back({kv.first, static_cast<uint8_t>(std::min(kv.second, 255))});
                    }
                }
            }
        }
    }

    // 3. Build DAG leaf table and per-target factor multisets.
    std::vector<DagNode> nodes;
    std::unordered_map<i64, int> val_to_node;

    auto get_or_add_leaf = [&](i64 v) -> int {
        auto it = val_to_node.find(v);
        if (it != val_to_node.end()) return it->second;
        int id = static_cast<int>(nodes.size());
        nodes.push_back({v, 0xFF, -1, -1});
        val_to_node[v] = id;
        return id;
    };

    // Track prime frequencies for favorite-prime seeding
    std::unordered_map<i64, int> prime_freq;
    std::vector<std::map<int, int>> msets(M);
    for (size_t i = 0; i < M; ++i) {
        if (core_val[i] <= 1) continue;
        for (const auto& kv : core_pp[i]) {
            i64 f = static_cast<i64>(kv.first);
            int lid = get_or_add_leaf(f);
            msets[i][lid] += kv.second;
            if (f <= 2000) prime_freq[f] += 1;
        }
    }

    for (const auto& kv : prime_freq) {
        if (kv.second >= 2) out_fav_primes.push_back(kv);
    }

    // Fast lookup of exact core values to reward contracting a pair that directly equals a target core!
    std::unordered_set<i64> core_val_set;
    for (i64 cv : core_val) core_val_set.insert(cv);

    // 4. Global Frequent-Subproduct CSE (Pippenger / Iterative Pair Contraction)
    // Repeatedly contract the highest-frequency pair (a, b) (incl. a == b squaring!) with val[a]*val[b] <= vl.
    std::vector<std::pair<i64, int>> cse_hubs_found;
    while (nodes.size() < 400) {
        std::map<std::pair<int, int>, int> pair_freq;
        for (size_t i = 0; i < M; ++i) {
            if (msets[i].empty()) continue;
            // Collect entries
            std::vector<std::pair<int, int>> items(msets[i].begin(), msets[i].end());
            for (size_t a = 0; a < items.size(); ++a) {
                int na = items[a].first;
                int ea = items[a].second;
                if (ea >= 2) {
                    i128 prod = static_cast<i128>(nodes[na].val) * nodes[na].val;
                    if (prod <= vl) pair_freq[{na, na}] += (ea / 2);
                }
                for (size_t b = a + 1; b < items.size(); ++b) {
                    int nb = items[b].first;
                    int eb = items[b].second;
                    i128 prod = static_cast<i128>(nodes[na].val) * nodes[nb].val;
                    if (prod <= vl) {
                        int lo = std::min(na, nb), hi = std::max(na, nb);
                        pair_freq[{lo, hi}] += std::min(ea, eb);
                    }
                }
            }
        }
        int best_a = -1, best_b = -1, best_freq = 1;
        double best_key = -1.0;
        for (const auto& kv : pair_freq) {
            int freq = kv.second;
            if (freq < 2) continue;
            int a = kv.first.first, b = kv.first.second;
            i64 pv = nodes[a].val * nodes[b].val;
            double key = static_cast<double>(freq) * 100.0;
            if (core_val_set.count(pv)) key += 180.0;  // Contracting directly onto a target core is huge!
            if (val_to_node.count(pv)) key += 90.0;    // Reusing an existing node value!
            // Slight preference for smaller intermediate products first (better sharing / lower liveness)
            key -= 0.15 * std::log2(static_cast<double>(pv) + 1.0);
            if (key > best_key) {
                best_key = key;
                best_freq = freq;
                best_a = a;
                best_b = b;
            }
        }
        if (best_freq < 2 || best_a < 0) break;

        i64 pv = nodes[best_a].val * nodes[best_b].val;
        int new_id = -1;
        auto it_ex = val_to_node.find(pv);
        if (it_ex != val_to_node.end()) {
            new_id = it_ex->second;
            // If it was previously a leaf (e.g. unlikely for composite), convert to internal MUL
            if (nodes[new_id].op == 0xFF) {
                nodes[new_id].op = OP_MUL;
                nodes[new_id].left = best_a;
                nodes[new_id].right = best_b;
            }
        } else {
            new_id = static_cast<int>(nodes.size());
            nodes.push_back({pv, OP_MUL, best_a, best_b});
            val_to_node[pv] = new_id;
        }
        if (pv >= 64 && best_freq >= 3) {
            cse_hubs_found.push_back({pv, best_freq});
        }

        // Substitute (best_a, best_b) -> new_id in every matching multiset
        for (size_t i = 0; i < M; ++i) {
            auto& ms = msets[i];
            if (best_a == best_b) {
                auto it = ms.find(best_a);
                if (it != ms.end() && it->second >= 2) {
                    int k = it->second / 2;
                    it->second -= 2 * k;
                    if (it->second == 0) ms.erase(it);
                    ms[new_id] += k;
                }
            } else {
                auto ita = ms.find(best_a);
                auto itb = ms.find(best_b);
                if (ita != ms.end() && itb != ms.end()) {
                    int k = std::min(ita->second, itb->second);
                    ita->second -= k;
                    itb->second -= k;
                    if (ita->second == 0) ms.erase(ita);
                    if (itb->second == 0) ms.erase(itb);
                    ms[new_id] += k;
                }
            }
        }
    }

    // Export top CSE hubs for Engine C
    for (const auto& kv : cse_hubs_found) {
        StructuralHub h;
        h.val = kv.first;
        h.score = kv.second * bitlen64(kv.first);
        for (size_t i = 0; i < M; ++i) {
            if (core_val[i] >= kv.first && (core_val[i] % kv.first) == 0) h.cluster_targets.push_back(i);
        }
        if (h.cluster_targets.size() >= 3) out_hubs.push_back(std::move(h));
    }

    // 5. Fold remaining factors per target core bottom-up (checking exact divisibility & existing nodes!)
    std::vector<int> core_node(M, -1);
    // Process cores in ascending order so smaller cores can serve as exact divisors of larger cores!
    std::vector<size_t> core_ord(M);
    std::iota(core_ord.begin(), core_ord.end(), 0);
    std::sort(core_ord.begin(), core_ord.end(),
              [&](size_t a, size_t b) { return core_val[a] < core_val[b]; });

    for (size_t idx : core_ord) {
        i64 cv = core_val[idx];
        if (cv <= 1) {
            core_node[idx] = get_or_add_leaf(1LL);
            continue;
        }
        auto it_cv = val_to_node.find(cv);
        if (it_cv != val_to_node.end()) {
            core_node[idx] = it_cv->second;
            continue;
        }

        // Check if an already-built smaller core_node divides cv with a very cheap quotient (1 factor!)
        int best_div_node = -1;
        i64 best_div_q = 0;
        int cur_rem_ops = 0;
        for (const auto& kv : msets[idx]) cur_rem_ops += kv.second;
        cur_rem_ops = std::max(0, cur_rem_ops - 1);

        if (cur_rem_ops >= 2) {
            for (size_t j : core_ord) {
                if (core_node[j] < 0 || core_val[j] <= 1 || core_val[j] >= cv) continue;
                if ((cv % core_val[j]) == 0) {
                    i64 q = cv / core_val[j];
                    if (val_to_node.count(q)) {
                        best_div_node = core_node[j];
                        best_div_q = q;
                        break;
                    }
                }
            }
        }
        if (best_div_node >= 0) {
            int qn = val_to_node[best_div_q];
            int nid = static_cast<int>(nodes.size());
            nodes.push_back({cv, OP_MUL, best_div_node, qn});
            val_to_node[cv] = nid;
            core_node[idx] = nid;
            continue;
        }

        // Expand remaining multiset into a flat list of node IDs and fold smallest pairs first
        std::vector<int> facs;
        for (const auto& kv : msets[idx]) {
            for (int c = 0; c < kv.second; ++c) facs.push_back(kv.first);
        }
        if (facs.empty()) {
            core_node[idx] = get_or_add_leaf(cv);
            continue;
        }
        while (facs.size() > 1) {
            // Check if any pair's product already exists in val_to_node!
            int pa = -1, pb = -1;
            for (size_t a = 0; a < facs.size() && pa < 0; ++a) {
                for (size_t b = a + 1; b < facs.size(); ++b) {
                    i128 pr = static_cast<i128>(nodes[facs[a]].val) * nodes[facs[b]].val;
                    if (pr <= vl && val_to_node.count(static_cast<i64>(pr))) {
                        pa = static_cast<int>(a);
                        pb = static_cast<int>(b);
                        break;
                    }
                }
            }
            if (pa < 0) {
                // Sort by ascending value and combine two smallest
                std::sort(facs.begin(), facs.end(),
                          [&](int a, int b) { return nodes[a].val < nodes[b].val; });
                pa = 0;
                pb = 1;
            }
            int na = facs[pa], nb = facs[pb];
            i64 pv = nodes[na].val * nodes[nb].val;
            int nid = -1;
            auto it = val_to_node.find(pv);
            if (it != val_to_node.end()) {
                nid = it->second;
            } else {
                nid = static_cast<int>(nodes.size());
                nodes.push_back({pv, OP_MUL, na, nb});
                val_to_node[pv] = nid;
            }
            // Remove pb then pa (pb > pa)
            facs.erase(facs.begin() + pb);
            facs.erase(facs.begin() + pa);
            facs.push_back(nid);
        }
        core_node[idx] = facs[0];
    }

    // 6. Reverse Division Shortcut Check: if core_i | core_j (core_i < core_j) and q = core_j / core_i
    // is already a cheap leaf/node, check if core_i has exclusive internal ops >= 2 -> replace with core_j / q!
    {
        const int NN = static_cast<int>(nodes.size());
        std::vector<int> ref_cnt(NN, 0);
        for (int u = 0; u < NN; ++u) {
            if (nodes[u].op != 0xFF) {
                ++ref_cnt[nodes[u].left];
                ++ref_cnt[nodes[u].right];
            }
        }
        for (size_t i = 0; i < M; ++i) ++ref_cnt[core_node[i]];

        // Helper to test reachability (prevent cycles)
        auto reaches = [&](int src, int dst) -> bool {
            if (src == dst) return true;
            std::vector<uint8_t> vis(NN, 0);
            std::vector<int> st = {src};
            vis[src] = 1;
            while (!st.empty()) {
                int u = st.back();
                st.pop_back();
                if (nodes[u].op == 0xFF) continue;
                int ch[2] = {nodes[u].left, nodes[u].right};
                for (int c : ch) {
                    if (c == dst) return true;
                    if (!vis[c]) {
                        vis[c] = 1;
                        st.push_back(c);
                    }
                }
            }
            return false;
        };

        for (size_t i = 0; i < M; ++i) {
            int ni = core_node[i];
            if (nodes[ni].op == 0xFF || ref_cnt[ni] > 1) continue;
            // Count exclusive internal nodes of ni
            int excl = 1;
            int ch[2] = {nodes[ni].left, nodes[ni].right};
            for (int c : ch) {
                if (nodes[c].op != 0xFF && ref_cnt[c] == 1) ++excl;
            }
            if (excl < 2) continue;
            for (size_t j = 0; j < M; ++j) {
                if (i == j || core_val[j] <= core_val[i] || (core_val[j] % core_val[i]) != 0) continue;
                i64 q = core_val[j] / core_val[i];
                auto itq = val_to_node.find(q);
                if (itq == val_to_node.end()) continue;
                int nj = core_node[j];
                int nq = itq->second;
                if (!reaches(nj, ni) && !reaches(nq, ni)) {
                    --ref_cnt[nodes[ni].left];
                    --ref_cnt[nodes[ni].right];
                    nodes[ni].op = OP_DIV;
                    nodes[ni].left = nj;
                    nodes[ni].right = nq;
                    ++ref_cnt[nj];
                    ++ref_cnt[nq];
                    break;
                }
            }
        }
    }

    // 7. Prune unreachable DAG nodes and compute consumer counts for min-liveness scheduling.
    const int NN = static_cast<int>(nodes.size());
    std::vector<uint8_t> needed(NN, 0);
    {
        std::vector<int> stk;
        for (size_t i = 0; i < M; ++i) {
            if (!needed[core_node[i]]) {
                needed[core_node[i]] = 1;
                stk.push_back(core_node[i]);
            }
        }
        while (!stk.empty()) {
            int u = stk.back();
            stk.pop_back();
            if (nodes[u].op != 0xFF) {
                if (!needed[nodes[u].left]) {
                    needed[nodes[u].left] = 1;
                    stk.push_back(nodes[u].left);
                }
                if (!needed[nodes[u].right]) {
                    needed[nodes[u].right] = 1;
                    stk.push_back(nodes[u].right);
                }
            }
        }
    }

    std::vector<std::vector<int>> consumers(NN);
    std::vector<int> rem_uses(NN, 0);
    std::vector<std::vector<size_t>> core_targets(NN);
    for (int u = 0; u < NN; ++u) {
        if (!needed[u] || nodes[u].op == 0xFF) continue;
        consumers[nodes[u].left].push_back(u);
        ++rem_uses[nodes[u].left];
        if (nodes[u].right != nodes[u].left) {
            consumers[nodes[u].right].push_back(u);
            ++rem_uses[nodes[u].right];
        } else {
            // Self-op u = a * a counts as 1 consumer event for liveness release
        }
    }
    for (size_t i = 0; i < M; ++i) {
        core_targets[core_node[i]].push_back(i);
        if (shift_val[i] != 0) ++rem_uses[core_node[i]];
    }

    // 8. Initialize StructPool with a compact prime-biased seed and emit the DAG in min-liveness order!
    std::vector<std::pair<i64, int>> fav_p(prime_freq.begin(), prime_freq.end());
    std::sort(fav_p.begin(), fav_p.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    if (fav_p.size() > 16) fav_p.resize(16);

    StructPool pool(p, 150, 16, get_thread_r2_table());
    int k_seed = std::min(pool.max_pool - 8, std::max(static_cast<int>(p.starting_values.size()) + 1, 10));
    if (k_seed < static_cast<int>(p.starting_values.size()) + 1) k_seed = static_cast<int>(p.starting_values.size()) + 1;
    pool.build_seed(k_seed, std::min<i64>(vl, 2000LL), uncovered, fav_p);

    std::vector<Instr> prog = pool.init_ops;
    i64 sim_regs[64];
    uint8_t sim_def[64];
    std::memset(sim_regs, 0, sizeof(sim_regs));
    std::memset(sim_def, 0, sizeof(sim_def));
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        sim_regs[i] = p.starting_values[i];
        sim_def[i] = 1;
    }

    std::vector<uint8_t> covered(M, 0);
    auto mark_cov = [&](i64 v) {
        auto it = std::lower_bound(uncovered.begin(), uncovered.end(), v);
        if (it != uncovered.end() && *it == v) covered[static_cast<size_t>(it - uncovered.begin())] = 1;
    };
    for (const Instr& ins : prog) {
        i64 rv = 0;
        eval_op_safe(ins.op, sim_regs[ins.i], sim_regs[ins.j], vl, rv);
        sim_regs[ins.d] = rv;
        sim_def[ins.d] = 1;
        mark_cov(rv);
    }

    std::vector<int> node_reg(NN, -1);
    std::vector<uint8_t> emitted(NN, 0);
    std::vector<int> indeg(NN, 0);
    for (int u = 0; u < NN; ++u) {
        if (!needed[u] || nodes[u].op == 0xFF) continue;
        indeg[u] = (nodes[u].left == nodes[u].right) ? 1 : 2;
    }

    // Map any needed node whose value is already in pool
    std::vector<int> ready;
    for (int u = 0; u < NN; ++u) {
        if (!needed[u]) continue;
        if (const uint8_t* pr = pool.pool_map.find(nodes[u].val)) {
            node_reg[u] = *pr;
            if (rem_uses[u] > 0) pool.pinned_reg[*pr] = true;
            emitted[u] = 1;
            mark_cov(nodes[u].val);
        }
    }
    // Recompute indeg given pre-emitted nodes
    for (int u = 0; u < NN; ++u) {
        if (!needed[u] || emitted[u]) continue;
        if (nodes[u].op == 0xFF) {
            ready.push_back(u);
        } else {
            int d = 0;
            if (!emitted[nodes[u].left]) ++d;
            if (nodes[u].right != nodes[u].left && !emitted[nodes[u].right]) ++d;
            indeg[u] = d;
            if (d == 0) ready.push_back(u);
        }
    }

    // Helper: unpin register if no active DAG node with rem_uses > 0 holds it
    auto refresh_pins = [&]() {
        std::memset(pool.pinned_reg, 0, sizeof(pool.pinned_reg));
        for (int u = 0; u < NN; ++u) {
            if (node_reg[u] >= 0 && rem_uses[u] > 0) {
                pool.pinned_reg[node_reg[u]] = true;
            }
        }
    };

    // Helper: spill one pinned DAG node (largest rem_uses or farthest use) if pool is completely full
    auto ensure_free_or_unpinned_reg = [&](int protect_a, int protect_b) {
        if (!pool.free_pool_regs.empty()) return;
        for (size_t sl = 0; sl < pool.pvals.size(); ++sl) {
            if (!pool.pinned_reg[pool.pregs[sl]] && pool.pvals[sl] != 1) return;
        }
        // All pool regs are pinned! Spill one DAG node other than protect_a/protect_b
        int spill_u = -1;
        int best_sc = -1;
        for (int u = 0; u < NN; ++u) {
            if (u == protect_a || u == protect_b) continue;
            if (node_reg[u] < 0 || rem_uses[u] <= 0) continue;
            if (nodes[u].val == 1) continue;
            // Prefer spilling cheaper-to-rebuild small values or high-val leaf
            int sc = (nodes[u].val <= 1000 ? 1000 : 0) + (nodes[u].op == 0xFF ? 200 : 0) + rem_uses[u];
            if (sc > best_sc) {
                best_sc = sc;
                spill_u = u;
            }
        }
        if (spill_u >= 0) {
            int r = node_reg[spill_u];
            for (int u = 0; u < NN; ++u) {
                if (node_reg[u] == r) node_reg[u] = -1;
            }
            refresh_pins();
        }
    };

    // Helper: ensure node `u` is currently live in a register (re-synthesizing if spilled!)
    auto ensure_node_live = [&](int u, int other_protect) -> uint8_t {
        if (node_reg[u] >= 0 && sim_def[node_reg[u]] && sim_regs[node_reg[u]] == nodes[u].val) {
            return static_cast<uint8_t>(node_reg[u]);
        }
        if (const uint8_t* pr = pool.pool_map.find(nodes[u].val)) {
            node_reg[u] = *pr;
            refresh_pins();
            return *pr;
        }
        ensure_free_or_unpinned_reg(u, other_protect);
        std::vector<i64> rem_t;
        for (size_t ti = 0; ti < M; ++ti)
            if (!covered[ti]) rem_t.push_back(uncovered[ti]);
        auto ops = pool.find_best_ops_for_target(nodes[u].val, sim_regs, sim_def, 140);
        uint8_t r = pool.commit_snippet(ops, nodes[u].val, rem_uses[u] >= 2, true, rem_t,
                                        sim_regs, sim_def, prog);
        for (size_t k = 0; k < prog.size(); ++k) {}
        mark_cov(nodes[u].val);
        node_reg[u] = r;
        // Invalidate any stale node_reg pointing to r with a different value
        for (int w = 0; w < NN; ++w) {
            if (w != u && node_reg[w] == r && nodes[w].val != nodes[u].val) node_reg[w] = -1;
        }
        refresh_pins();
        return r;
    };

    // Helper: emit shifted targets attached to core node `u` immediately while `u` is live!
    auto emit_attached_targets = [&](int u) {
        if (core_targets[u].empty()) return;
        for (size_t ti : core_targets[u]) {
            if (covered[ti]) {
                if (shift_val[ti] != 0) --rem_uses[u];
                continue;
            }
            i64 T = uncovered[ti];
            i64 sh = shift_val[ti];
            if (sh == 0) {
                mark_cov(T);
                continue;
            }
            uint8_t ru = ensure_node_live(u, -1);
            // Option 1: core_u +- |sh|
            std::vector<Instr> ops_shift;
            i64 abs_sh = std::llabs(sh);
            pool.ensure_tables();
            uint8_t rsh = pool.s1;
            if (pool.emit_le2(abs_sh, pool.s1, rsh, ops_shift)) {
                ops_shift.push_back({sh > 0 ? OP_ADD : OP_SUB, ru, rsh, pool.s0});
            } else {
                auto tmp = pool.find_best_ops_for_target(abs_sh, sim_regs, sim_def, 100);
                if (!tmp.empty()) {
                    ops_shift = std::move(tmp);
                    ops_shift.push_back({sh > 0 ? OP_ADD : OP_SUB, ru, pool.s0, pool.s0});
                }
            }
            // Option 2: direct synthesis from live pool (only if ops_shift > 1 op)
            std::vector<Instr> chosen = ops_shift;
            if (chosen.empty() || chosen.size() > 1) {
                auto direct = pool.find_best_ops_for_target(T, sim_regs, sim_def, 100);
                if (!direct.empty() && (chosen.empty() || direct.size() < chosen.size())) {
                    chosen = std::move(direct);
                }
            }
            std::vector<i64> rem_t;
            for (size_t k = 0; k < M; ++k)
                if (!covered[k] && k != ti) rem_t.push_back(uncovered[k]);
            --rem_uses[u];
            refresh_pins();
            uint8_t rdst = pool.commit_snippet(chosen, T, false, false, rem_t, sim_regs, sim_def, prog);
            for (int w = 0; w < NN; ++w) {
                if (node_reg[w] == rdst && nodes[w].val != T) node_reg[w] = -1;
            }
            mark_cov(T);
            // Mark any intermediate targets hit
            for (size_t k = 0; k < M; ++k) {
                if (!covered[k] && pool.pool_map.find(uncovered[k]) != nullptr) covered[k] = 1;
            }
        }
        refresh_pins();
    };

    // Emit attached targets for any pre-emitted nodes
    for (int u = 0; u < NN; ++u) {
        if (emitted[u]) emit_attached_targets(u);
    }

    // Min-liveness topological emission loop!
    while (!ready.empty()) {
        // Select best ready node:
        //   0: already in pool (0 ops)
        //   1: internal op freeing >= 1 dying input (net live <= 0)
        //   2: internal op whose inputs are BOTH currently live
        //   3: leaf node that unblocks an internal op whose OTHER operand is already emitted!
        //   4: leaf node with smallest value (cheap to build & widely shared)
        //   5: remaining internal ops
        size_t best_pos = 0;
        std::tuple<int, int, i64> best_prio = {99, 9999, std::numeric_limits<i64>::max()};

        for (size_t idx = 0; idx < ready.size(); ++idx) {
            int u = ready[idx];
            std::tuple<int, int, i64> pr;
            if (pool.pool_map.find(nodes[u].val) != nullptr) {
                pr = {0, 0, nodes[u].val};
            } else if (nodes[u].op != 0xFF) {
                int la = nodes[u].left, rb = nodes[u].right;
                int freed = (rem_uses[la] == 1 ? 1 : 0) + (rb != la && rem_uses[rb] == 1 ? 1 : 0);
                int net = (rem_uses[u] > 0 ? 1 : 0) - freed;
                if (net <= 0) pr = {1, net, nodes[u].val};
                else pr = {2, -freed * 10 + rem_uses[u], nodes[u].val};
            } else {
                // Leaf node: check how many consumers become immediately ready if we emit u now
                int unblocks = 0;
                for (int c : consumers[u]) {
                    if (indeg[c] == 1) ++unblocks;
                }
                if (unblocks > 0) pr = {3, -unblocks, nodes[u].val};
                else pr = {4, -rem_uses[u], nodes[u].val};
            }
            if (pr < best_prio) {
                best_prio = pr;
                best_pos = idx;
            }
        }

        int u = ready[best_pos];
        ready[best_pos] = ready.back();
        ready.pop_back();
        if (emitted[u]) continue;

        if (const uint8_t* pr = pool.pool_map.find(nodes[u].val)) {
            node_reg[u] = *pr;
            emitted[u] = 1;
            mark_cov(nodes[u].val);
        } else if (nodes[u].op == 0xFF) {
            // Emit leaf just-in-time via StructPool
            uint8_t r = ensure_node_live(u, -1);
            node_reg[u] = r;
            emitted[u] = 1;
        } else {
            int la = nodes[u].left;
            int rb = nodes[u].right;
            uint8_t ra = ensure_node_live(la, rb);
            uint8_t rb_reg = (rb == la) ? ra : ensure_node_live(rb, la);
            // Re-check ra in case ensuring rb spilled la (rare)
            if (sim_regs[ra] != nodes[la].val) ra = ensure_node_live(la, rb);

            // Pick destination register: reuse a dying input register if safe!
            uint8_t dst = pool.s0;
            bool reused_dying = false;
            if (rem_uses[la] == 1 && nodes[la].val != 1 &&
                (rb == la || rem_uses[rb] > 0)) {
                dst = ra;
                reused_dying = true;
            } else if (rb != la && rem_uses[rb] == 1 && nodes[rb].val != 1) {
                dst = rb_reg;
                reused_dying = true;
            } else if (rem_uses[u] > 0) {
                ensure_free_or_unpinned_reg(la, rb);
                if (!pool.free_pool_regs.empty()) {
                    dst = pool.free_pool_regs.back();
                    pool.free_pool_regs.pop_back();
                } else {
                    int dummy_lr[64];
                    for (int r = 0; r < 64; ++r) dummy_lr[r] = -1;
                    dummy_lr[ra] = 0;
                    dummy_lr[rb_reg] = 0;
                    bool dummy_cl[64];
                    std::memset(dummy_cl, 0, sizeof(dummy_cl));
                    std::vector<i64> rem_t;
                    for (size_t k = 0; k < M; ++k)
                        if (!covered[k]) rem_t.push_back(uncovered[k]);
                    int vic = pool.choose_victim_slot(nodes[u].val, rem_uses[u] >= 2, 0, dummy_lr,
                                                      dummy_cl, rem_t);
                    if (vic >= 0) dst = pool.pregs[vic];
                    else dst = pool.s0;
                }
            } else {
                // Leaf DAG node (target with shift == 0 and no further consumers): put into free reg if available
                if (!pool.free_pool_regs.empty()) {
                    dst = pool.free_pool_regs.back();
                    pool.free_pool_regs.pop_back();
                } else {
                    dst = pool.s0;
                }
            }

            Instr ins{nodes[u].op, ra, rb_reg, dst};
            i64 rv = 0;
            if (eval_op_safe(ins.op, sim_regs[ins.i], sim_regs[ins.j], vl, rv) && rv == nodes[u].val) {
                prog.push_back(ins);
                sim_regs[dst] = rv;
                sim_def[dst] = 1;
                mark_cov(rv);
                if (dst != pool.s0 && dst != pool.s1 && dst != pool.s2) {
                    pool.register_value_in_pool(rv, dst, rem_uses[u] >= 2);
                    node_reg[u] = dst;
                    for (int w = 0; w < NN; ++w) {
                        if (w != u && node_reg[w] == dst && nodes[w].val != rv) node_reg[w] = -1;
                    }
                } else {
                    node_reg[u] = -1;
                }
            } else {
                // Fallback: synthesize directly via StructPool
                uint8_t r = ensure_node_live(u, -1);
                node_reg[u] = r;
            }
            emitted[u] = 1;

            --rem_uses[la];
            if (rb != la) --rem_uses[rb];
            if (reused_dying) {
                if (dst == ra) node_reg[la] = -1;
                if (dst == rb_reg) node_reg[rb] = -1;
            }
            refresh_pins();
        }

        emit_attached_targets(u);

        for (int c : consumers[u]) {
            if (!emitted[c]) {
                --indeg[c];
                if (indeg[c] == 0) ready.push_back(c);
            }
        }
    }

    // Cover any remaining uncovered targets via pool-beam (safety net)
    std::memset(pool.pinned_reg, 0, sizeof(pool.pinned_reg));
    for (size_t i = 0; i < M; ++i) {
        if (covered[i]) continue;
        i64 T = uncovered[i];
        std::vector<i64> rem_t;
        for (size_t k = 0; k < M; ++k)
            if (!covered[k] && k != i) rem_t.push_back(uncovered[k]);
        auto ops = pool.find_best_ops_for_target(T, sim_regs, sim_def, 180);
        pool.commit_snippet(ops, T, false, false, rem_t, sim_regs, sim_def, prog);
        mark_cov(T);
    }

    if (!verify_program(p, prog)) return {};
    return optimize_cse_dce(p, std::move(prog));
}

static std::vector<Instr> solve_engine_a(const Puzzle& p, const std::vector<i64>& uncovered,
                                         std::vector<StructuralHub>& out_hubs,
                                         std::vector<std::pair<i64, int>>& out_fav_primes) {
    std::vector<Instr> best;
    // Variant A1: Shifted-Smooth (+-64) + Global Pair-Contraction CSE
    auto c1 = run_engine_a_variant(p, uncovered, true, out_hubs, out_fav_primes);
    if (!c1.empty() && verify_program(p, c1)) best = std::move(c1);

    // Variant A2: Exact-only + Global Pair-Contraction CSE (great for exact multiplicative targets!)
    std::vector<StructuralHub> dummy_hubs;
    std::vector<std::pair<i64, int>> dummy_fav;
    auto c2 = run_engine_a_variant(p, uncovered, false, dummy_hubs, dummy_fav);
    if (!c2.empty() && verify_program(p, c2) && (best.empty() || c2.size() < best.size())) {
        best = std::move(c2);
    }
    return best;
}

// ---------- ENGINE B: Difference-GCD Affine + CF Rational + 3-Target Linear Arborescence ----------

struct AffineCluster {
    i64 H = 0;
    i64 R = 0;
    std::vector<size_t> indices;  // sorted by T_i ascending
    int est_saving = 0;
};

static std::vector<AffineCluster> discover_diff_gcd_clusters(const std::vector<i64>& uncovered, i64 vl) {
    const size_t M = uncovered.size();
    std::vector<AffineCluster> out;
    if (M < 2) return out;

    // Collect differences across adjacent and close target pairs (all pairs when M <= 40)
    std::vector<i64> diffs;
    diffs.reserve(M * 16);
    const size_t max_span = (M <= 40) ? M : 12;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = i + 1; j < std::min(M, i + max_span); ++j) {
            i64 d = uncovered[j] - uncovered[i];
            if (d >= 100 && d <= vl) diffs.push_back(d);
        }
    }
    if (diffs.size() < 2) return out;

    // Compute pairwise GCDs among differences (all adjacent-diff pairs + sampled pairs)
    FlatValMap<uint32_t> h_hits;
    h_hits.init(1024);
    std::vector<i64> h_list;
    h_list.reserve(512);

    auto record_h = [&](i64 g) {
        if (g < 100 || g > vl) return;
        if (uint32_t* cnt = h_hits.find_mut(g)) {
            ++(*cnt);
        } else {
            h_hits.insert_if_absent(g, 1);
            h_list.push_back(g);
        }
    };

    const size_t ND = diffs.size();
    for (size_t a = 0; a < ND; ++a) {
        size_t lim = (ND <= 160) ? ND : std::min(ND, a + 48);
        for (size_t b = a + 1; b < lim; ++b) {
            i64 g = fast_gcd(diffs[a], diffs[b]);
            if (g >= 100) record_h(g);
        }
    }

    if (h_list.empty()) return out;

    // Rank top candidate moduli H by hits * log2(H) (plus top largest H)
    std::vector<std::pair<double, i64>> scored;
    scored.reserve(h_list.size());
    for (i64 h : h_list) {
        uint32_t cnt = *h_hits.find(h);
        double w = static_cast<double>(cnt) * std::log2(static_cast<double>(h));
        if (h >= 1000) w *= 2.5;
        scored.push_back({w, h});
    }
    std::sort(scored.begin(), scored.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    std::vector<i64> top_h;
    std::unordered_set<i64> seen_h;
    for (size_t i = 0; i < scored.size() && top_h.size() < 24; ++i) {
        if (seen_h.insert(scored[i].second).second) top_h.push_back(scored[i].second);
    }
    std::sort(h_list.begin(), h_list.end(), std::greater<i64>());
    for (size_t i = 0; i < h_list.size() && top_h.size() < 32; ++i) {
        if (seen_h.insert(h_list[i]).second) top_h.push_back(h_list[i]);
    }

    for (i64 H : top_h) {
        // Bucket targets by residue R = T % H (and also merge near-residues within +-16!)
        std::vector<std::pair<i64, size_t>> rems;
        rems.reserve(M);
        for (size_t i = 0; i < M; ++i) rems.push_back({uncovered[i] % H, i});
        std::sort(rems.begin(), rems.end());

        size_t i = 0;
        while (i < M) {
            size_t j = i + 1;
            // First try exact same residue
            while (j < M && rems[j].first == rems[i].first) ++j;
            size_t exact_cnt = j - i;
            // Also check near-residue cluster within +-16
            size_t j_near = j;
            while (j_near < M && rems[j_near].first - rems[i].first <= 16) ++j_near;

            size_t end_pos = (j_near - i >= 3 && j_near > j) ? j_near : j;
            size_t cnt = end_pos - i;
            if (cnt >= 3 || (cnt >= 2 && H >= 10000)) {
                AffineCluster cl;
                cl.H = H;
                cl.R = rems[i].first;
                for (size_t k = i; k < end_pos; ++k) cl.indices.push_back(rems[k].second);
                std::sort(cl.indices.begin(), cl.indices.end());

                // Estimate true net op saving vs building each cluster target independently:
                // Independent cost ~= sum bitlen(T_k)*0.45; Affine cost ~= cost(H) + cost(T_0) + sum step_cost(dm)
                int ind_est = 0;
                for (size_t idx : cl.indices) ind_est += std::max(3, bitlen64(uncovered[idx]) / 3);
                int aff_est = std::max(2, bitlen64(H) / 3) + std::max(3, bitlen64(uncovered[cl.indices[0]]) / 3);
                bool steps_feasible = true;
                for (size_t k = 1; k < cl.indices.size(); ++k) {
                    i64 prev_t = uncovered[cl.indices[k - 1]];
                    i64 cur_t = uncovered[cl.indices[k]];
                    i64 dm = (cur_t - prev_t + H / 2) / H;
                    i64 rem_e = std::llabs((cur_t - prev_t) - dm * H);
                    if (dm < 1 || static_cast<i128>(dm) * H > vl) {
                        steps_feasible = false;
                        break;
                    }
                    int sc = (dm == 1) ? 1 : (dm <= 32 ? 2 : std::max(3, bitlen64(dm) / 2 + 1));
                    if (rem_e > 0) sc += (rem_e <= 16 ? 1 : 2);
                    aff_est += sc;
                }
                if (steps_feasible && (ind_est - aff_est > 0 || (exact_cnt >= 3 && H >= 1000))) {
                    cl.est_saving = std::max(1, ind_est - aff_est) + (exact_cnt >= 3 ? static_cast<int>(exact_cnt) * 2 : 0);
                    out.push_back(std::move(cl));
                }
            }
            i = j;
        }
    }

    std::sort(out.begin(), out.end(), [](const AffineCluster& a, const AffineCluster& b) {
        if (a.est_saving != b.est_saving) return a.est_saving > b.est_saving;
        return a.H > b.H;
    });
    if (out.size() > 8) out.resize(8);
    return out;
}

enum EdgeKind : uint8_t {
    EK_NONE = 0,
    EK_ROOT = 1,
    EK_ADD_E = 2,       // dst = src + e
    EK_SUB_E = 3,       // dst = src - e
    EK_MUL_E = 4,       // dst = q * src (+ or -) e
    EK_DIV_ORD_A = 5,   // dst = (src (+ or -) e1) / d
    EK_DIV_ORD_B = 6,   // dst = (src / d) (+ or -) e2
    EK_CF_ORD_A1 = 7,   // dst = (p * src (+ or -) e) / q
    EK_CF_ORD_A2 = 8,   // dst = (p * src) / q (+ or -) e
    EK_CF_ORD_B = 9     // dst = ((src (+ or -) e1) / q) * p (+ or -) e2
};

struct RelEdgeSpec {
    int cost = INF_COST;
    EdgeKind kind = EK_NONE;
    i64 p = 1;
    i64 q = 1;
    i64 e1 = 0;  // signed (+ = add, - = sub)
    i64 e2 = 0;  // signed (+ = add, - = sub)
};

// Fast cost estimate for a small/medium coefficient using `pool`
static inline int coeff_cost_est(const StructPool& pool, i64 c) {
    if (c <= 0) return 0;
    int c2 = pool.fast_cost_le2(c);
    if (c2 <= 2) return c2;
    if (c <= 64) return 3;
    if (c <= 1024) return 4;
    if (c <= 100000) return 6;
    return INF_COST;
}

static RelEdgeSpec find_best_directed_edge(const StructPool& pool, i64 src, i64 dst, int max_allow) {
    RelEdgeSpec best;
    best.cost = max_allow;
    const i64 vl = pool.vl;
    if (src == dst) return best;

    // 1. Additive: dst = src +- e
    {
        i64 diff = (dst > src) ? (dst - src) : (src - dst);
        if (diff <= 100000LL || pool.fast_cost_le2(diff) <= 2) {
            int ce = coeff_cost_est(pool, diff);
            if (ce + 1 < best.cost) {
                best = {ce + 1, dst > src ? EK_ADD_E : EK_SUB_E, 1, 1, diff, 0};
            }
        }
    }

    // 2. Multiplicative: dst = q * src +- e (q in [2..2048])
    if (dst >= src && src >= 2) {
        i64 q0 = (dst + src / 2) / src;
        if (q0 >= 2 && q0 <= 2048) {
            for (i64 q = std::max<i64>(2, q0 - 1); q <= q0 + 1; ++q) {
                i128 prod128 = static_cast<i128>(q) * src;
                if (prod128 > vl) continue;
                i64 prod = static_cast<i64>(prod128);
                i64 e = dst - prod;
                i64 ae = std::llabs(e);
                if (ae > 100000LL && pool.fast_cost_le2(ae) > 2) continue;
                int cq = (q == 2) ? 0 : coeff_cost_est(pool, q);
                if (cq >= best.cost) continue;
                int ce = (ae == 0) ? 0 : coeff_cost_est(pool, ae);
                int tot = cq + 1 + (ae > 0 ? ce + 1 : 0);
                if (tot < best.cost) {
                    best = {tot, EK_MUL_E, q, 1, e, 0};
                }
            }
        }
    }

    // 3. Exact / near division: (src +- e1)/d or (src/d) +- e2 (d in [2..2048])
    if (src > dst && dst >= 2) {
        i64 d0 = (src + dst / 2) / dst;
        if (d0 >= 2 && d0 <= 2048) {
            for (i64 d = std::max<i64>(2, d0 - 1); d <= d0 + 1; ++d) {
                int cd = coeff_cost_est(pool, d);
                if (cd + 1 >= best.cost) continue;
                // Order A: (src + e1) / d == dst
                i128 dt128 = static_cast<i128>(d) * dst;
                if (dt128 <= vl) {
                    i64 e1 = static_cast<i64>(dt128) - src;
                    i64 ae1 = std::llabs(e1);
                    if (ae1 <= 100000LL || pool.fast_cost_le2(ae1) <= 2) {
                        int ce1 = (ae1 == 0) ? 0 : coeff_cost_est(pool, ae1);
                        int tot = cd + 1 + (ae1 > 0 ? ce1 + 1 : 0);
                        if (tot < best.cost) {
                            best = {tot, EK_DIV_ORD_A, 1, d, e1, 0};
                        }
                    }
                }
                // Order B: (src / d) + e2 == dst
                if ((src % d) == 0) {
                    i64 e2 = dst - (src / d);
                    i64 ae2 = std::llabs(e2);
                    if (ae2 <= 100000LL || pool.fast_cost_le2(ae2) <= 2) {
                        int ce2 = (ae2 == 0) ? 0 : coeff_cost_est(pool, ae2);
                        int tot = cd + 1 + (ae2 > 0 ? ce2 + 1 : 0);
                        if (tot < best.cost) {
                            best = {tot, EK_DIV_ORD_B, 1, d, 0, e2};
                        }
                    }
                }
            }
        }
    }

    // 4. Continued-Fraction Rational Links |q * dst - p * src| = e (1 <= p, q <= 128)!
    if (src >= 16 && dst >= 16 && best.cost > 3) {
        auto convs = get_cf_convergents(dst, src, 128);
        for (const auto& pq : convs) {
            i64 pn = pq.first, qd = pq.second;
            if (pn < 2 || qd < 2) continue;
            int cp = (pn == 2) ? 0 : coeff_cost_est(pool, pn);
            int cq = coeff_cost_est(pool, qd);
            if (cp + cq + 2 >= best.cost) continue;

            // Order A1: (pn * src + e1) / qd == dst (requires pn*src <= vl and qd*dst <= vl)
            i128 psrc128 = static_cast<i128>(pn) * src;
            i128 qdst128 = static_cast<i128>(qd) * dst;
            if (psrc128 <= vl && qdst128 <= vl) {
                i64 e1 = static_cast<i64>(qdst128) - static_cast<i64>(psrc128);
                i64 ae1 = std::llabs(e1);
                if (ae1 <= 100000LL || pool.fast_cost_le2(ae1) <= 2) {
                    int ce1 = (ae1 == 0) ? 0 : coeff_cost_est(pool, ae1);
                    int tot = cp + 1 + (ae1 > 0 ? ce1 + 1 : 0) + cq + 1;
                    if (tot < best.cost) {
                        best = {tot, EK_CF_ORD_A1, pn, qd, e1, 0};
                    }
                }
            }

            // Order A2: (pn * src) / qd + e2 == dst (when qd | pn*src and pn*src <= vl)
            if (psrc128 <= vl && (static_cast<i64>(psrc128) % qd) == 0) {
                i64 base = static_cast<i64>(psrc128) / qd;
                i64 e2 = dst - base;
                i64 ae2 = std::llabs(e2);
                if (ae2 <= 100000LL || pool.fast_cost_le2(ae2) <= 2) {
                    int ce2 = (ae2 == 0) ? 0 : coeff_cost_est(pool, ae2);
                    int tot = cp + 1 + cq + 1 + (ae2 > 0 ? ce2 + 1 : 0);
                    if (tot < best.cost) {
                        best = {tot, EK_CF_ORD_A2, pn, qd, 0, e2};
                    }
                }
            }

            // Order B: ((src + e1) / qd) * pn + e2 == dst (works even when pn*src > vl!)
            i64 rem = src % qd;
            i64 e1_cands[2] = {-rem, rem == 0 ? 0 : (qd - rem)};
            for (int ci = 0; ci < (rem == 0 ? 1 : 2); ++ci) {
                i64 e1 = e1_cands[ci];
                i128 adj128 = static_cast<i128>(src) + e1;
                if (adj128 < qd || adj128 > vl) continue;
                i64 qv = static_cast<i64>(adj128) / qd;
                i128 base128 = static_cast<i128>(qv) * pn;
                if (base128 > vl) continue;
                i64 e2 = dst - static_cast<i64>(base128);
                i64 ae1 = std::llabs(e1);
                i64 ae2 = std::llabs(e2);
                if (ae2 > 100000LL && pool.fast_cost_le2(ae2) > 2) continue;
                int ce1 = (ae1 == 0) ? 0 : coeff_cost_est(pool, ae1);
                int ce2 = (ae2 == 0) ? 0 : coeff_cost_est(pool, ae2);
                int tot = (ae1 > 0 ? ce1 + 1 : 0) + cq + 1 + cp + 1 + (ae2 > 0 ? ce2 + 1 : 0);
                if (tot < best.cost) {
                    best = {tot, EK_CF_ORD_B, pn, qd, e1, e2};
                }
            }
        }
    }

    return best;
}

// Emit a RelEdgeSpec from live `src_reg` into `pool.s0` using live `pool` (verified!)
static std::vector<Instr> emit_rel_edge_snippet(StructPool& pool, const RelEdgeSpec& e,
                                                uint8_t src_reg, i64 dst_val,
                                                const i64 sim_regs[64], const uint8_t sim_def[64]) {
    pool.ensure_tables();
    std::vector<Instr> ops;

    // Helper: emit coefficient c into `scratch` (returns actual reg holding c; leaves s0 untouched if scratch!=s0)
    auto emit_coeff = [&](i64 c, uint8_t scratch, uint8_t& out_r) -> bool {
        if (pool.emit_le2(c, scratch, out_r, ops)) return true;
        if (scratch == pool.s1) {
            if (pool.try_emit_cost3(c, pool.s1, pool.s2, ops)) {
                out_r = pool.s1;
                return true;
            }
        }
        // Fallback: synthesize into s0 ONLY if ops is currently empty (s0 not holding intermediate!)
        if (ops.empty()) {
            auto sub = pool.find_best_ops_for_target(c, sim_regs, sim_def, 120);
            if (!sub.empty()) {
                ops.insert(ops.end(), sub.begin(), sub.end());
                out_r = pool.s0;
                return true;
            }
        }
        // General small fallback into s1 using binary with 1 if c is small
        if (scratch == pool.s1 && c <= 2048) {
            if (const uint8_t* r1 = pool.pool_map.find(1LL)) {
                uint8_t rone = *r1;
                if (c == 1) {
                    out_r = rone;
                    return true;
                }
                int msb = 63 - __builtin_clzll(static_cast<u64>(c));
                ops.push_back({OP_ADD, rone, rone, pool.s1});
                if ((c >> (msb - 1)) & 1LL) ops.push_back({OP_ADD, pool.s1, rone, pool.s1});
                for (int b = msb - 2; b >= 0; --b) {
                    ops.push_back({OP_ADD, pool.s1, pool.s1, pool.s1});
                    if ((c >> b) & 1LL) ops.push_back({OP_ADD, pool.s1, rone, pool.s1});
                }
                out_r = pool.s1;
                return true;
            }
        }
        return false;
    };

    if (e.kind == EK_ADD_E || e.kind == EK_SUB_E) {
        uint8_t re = pool.s1;
        if (!emit_coeff(std::llabs(e.e1), pool.s1, re)) return {};
        ops.push_back({e.kind == EK_ADD_E ? OP_ADD : OP_SUB, src_reg, re, pool.s0});
    } else if (e.kind == EK_MUL_E) {
        if (e.p == 2) {
            ops.push_back({OP_ADD, src_reg, src_reg, pool.s0});
        } else {
            uint8_t rp = pool.s1;
            if (!emit_coeff(e.p, pool.s1, rp)) return {};
            ops.push_back({OP_MUL, src_reg, rp, pool.s0});
        }
        if (e.e1 != 0) {
            uint8_t re = pool.s1;
            if (!emit_coeff(std::llabs(e.e1), pool.s1, re)) return {};
            ops.push_back({e.e1 > 0 ? OP_ADD : OP_SUB, pool.s0, re, pool.s0});
        }
    } else if (e.kind == EK_DIV_ORD_A) {
        uint8_t rnum = src_reg;
        if (e.e1 != 0) {
            uint8_t re = pool.s1;
            if (!emit_coeff(std::llabs(e.e1), pool.s1, re)) return {};
            ops.push_back({e.e1 > 0 ? OP_ADD : OP_SUB, src_reg, re, pool.s0});
            rnum = pool.s0;
        }
        uint8_t rd = pool.s1;
        if (!emit_coeff(e.q, pool.s1, rd)) return {};
        ops.push_back({OP_DIV, rnum, rd, pool.s0});
    } else if (e.kind == EK_DIV_ORD_B) {
        uint8_t rd = pool.s1;
        if (!emit_coeff(e.q, pool.s1, rd)) return {};
        ops.push_back({OP_DIV, src_reg, rd, pool.s0});
        if (e.e2 != 0) {
            uint8_t re = pool.s1;
            if (!emit_coeff(std::llabs(e.e2), pool.s1, re)) return {};
            ops.push_back({e.e2 > 0 ? OP_ADD : OP_SUB, pool.s0, re, pool.s0});
        }
    } else if (e.kind == EK_CF_ORD_A1) {
        if (e.p == 2) {
            ops.push_back({OP_ADD, src_reg, src_reg, pool.s0});
        } else {
            uint8_t rp = pool.s1;
            if (!emit_coeff(e.p, pool.s1, rp)) return {};
            ops.push_back({OP_MUL, src_reg, rp, pool.s0});
        }
        if (e.e1 != 0) {
            uint8_t re = pool.s1;
            if (!emit_coeff(std::llabs(e.e1), pool.s1, re)) return {};
            ops.push_back({e.e1 > 0 ? OP_ADD : OP_SUB, pool.s0, re, pool.s0});
        }
        uint8_t rq = pool.s1;
        if (!emit_coeff(e.q, pool.s1, rq)) return {};
        ops.push_back({OP_DIV, pool.s0, rq, pool.s0});
    } else if (e.kind == EK_CF_ORD_A2) {
        if (e.p == 2) {
            ops.push_back({OP_ADD, src_reg, src_reg, pool.s0});
        } else {
            uint8_t rp = pool.s1;
            if (!emit_coeff(e.p, pool.s1, rp)) return {};
            ops.push_back({OP_MUL, src_reg, rp, pool.s0});
        }
        uint8_t rq = pool.s1;
        if (!emit_coeff(e.q, pool.s1, rq)) return {};
        ops.push_back({OP_DIV, pool.s0, rq, pool.s0});
        if (e.e2 != 0) {
            uint8_t re = pool.s1;
            if (!emit_coeff(std::llabs(e.e2), pool.s1, re)) return {};
            ops.push_back({e.e2 > 0 ? OP_ADD : OP_SUB, pool.s0, re, pool.s0});
        }
    } else if (e.kind == EK_CF_ORD_B) {
        uint8_t rcur = src_reg;
        if (e.e1 != 0) {
            uint8_t re1 = pool.s1;
            if (!emit_coeff(std::llabs(e.e1), pool.s1, re1)) return {};
            ops.push_back({e.e1 > 0 ? OP_ADD : OP_SUB, src_reg, re1, pool.s0});
            rcur = pool.s0;
        }
        uint8_t rq = pool.s1;
        if (!emit_coeff(e.q, pool.s1, rq)) return {};
        ops.push_back({OP_DIV, rcur, rq, pool.s0});
        if (e.p == 2) {
            ops.push_back({OP_ADD, pool.s0, pool.s0, pool.s0});
        } else {
            uint8_t rp = pool.s1;
            if (!emit_coeff(e.p, pool.s1, rp)) return {};
            ops.push_back({OP_MUL, pool.s0, rp, pool.s0});
        }
        if (e.e2 != 0) {
            uint8_t re2 = pool.s1;
            if (!emit_coeff(std::llabs(e.e2), pool.s1, re2)) return {};
            ops.push_back({e.e2 > 0 ? OP_ADD : OP_SUB, pool.s0, re2, pool.s0});
        }
    } else {
        return {};
    }

    if (!ops.empty() && pool.verify_snippet(ops, dst_val, pool.s0, sim_regs, sim_def)) {
        return ops;
    }
    return {};
}

// Engine B Sub-strategy 1: Affine-Cluster-First Emission (specifically crushes T_i = m_i*H + R with large R!)
static std::vector<Instr> run_affine_cluster_first(const Puzzle& p, const std::vector<i64>& uncovered,
                                                   const std::vector<AffineCluster>& clusters,
                                                   const std::vector<std::pair<i64, int>>& fav_primes) {
    if (clusters.empty() || p.registers < 6) return {};
    const size_t M = uncovered.size();
    const i64 vl = p.value_limit;

    StructPool pool(p, 160, 18, get_thread_r2_table());
    int k_seed = std::min(pool.max_pool - 8, std::max(static_cast<int>(p.starting_values.size()) + 1, 10));
    pool.build_seed(k_seed, std::min<i64>(vl, 150000LL), uncovered, fav_primes);

    std::vector<Instr> prog = pool.init_ops;
    i64 sim_regs[64];
    uint8_t sim_def[64];
    std::memset(sim_regs, 0, sizeof(sim_regs));
    std::memset(sim_def, 0, sizeof(sim_def));
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        sim_regs[i] = p.starting_values[i];
        sim_def[i] = 1;
    }
    std::vector<uint8_t> covered(M, 0);
    size_t rem_cnt = M;
    auto mark_cov = [&](i64 v) {
        auto it = std::lower_bound(uncovered.begin(), uncovered.end(), v);
        if (it != uncovered.end() && *it == v) {
            size_t idx = static_cast<size_t>(it - uncovered.begin());
            if (!covered[idx]) {
                covered[idx] = 1;
                --rem_cnt;
            }
        }
    };
    for (const Instr& ins : prog) {
        i64 rv = 0;
        eval_op_safe(ins.op, sim_regs[ins.i], sim_regs[ins.j], vl, rv);
        sim_regs[ins.d] = rv;
        sim_def[ins.d] = 1;
        mark_cov(rv);
    }

    auto collect_rem = [&]() -> std::vector<i64> {
        std::vector<i64> r;
        r.reserve(rem_cnt);
        for (size_t i = 0; i < M; ++i)
            if (!covered[i]) r.push_back(uncovered[i]);
        return r;
    };

    // Process top 2 non-overlapping affine clusters
    int clusters_done = 0;
    for (const AffineCluster& cl : clusters) {
        if (clusters_done >= 2 || rem_cnt == 0) break;
        std::vector<size_t> active;
        for (size_t idx : cl.indices) {
            if (!covered[idx]) active.push_back(idx);
        }
        if (active.size() < 2) continue;

        // 1. Materialize and pin H!
        uint8_t rH = INVALID_REG;
        if (const uint8_t* pr = pool.pool_map.find(cl.H)) {
            rH = *pr;
        } else {
            auto ops_h = pool.find_best_ops_for_target(cl.H, sim_regs, sim_def, 200);
            rH = pool.commit_snippet(ops_h, cl.H, true, true, collect_rem(), sim_regs, sim_def, prog);
            mark_cov(cl.H);
        }
        if (rH == pool.s0 || rH == INVALID_REG || sim_regs[rH] != cl.H) continue;
        pool.pinned_reg[rH] = true;

        // 2. Materialize anchor (cheapest of R or T_0 if R > 0)
        size_t first_idx = active[0];
        i64 T0 = uncovered[first_idx];
        uint8_t r_prev = INVALID_REG;
        if (const uint8_t* pr = pool.pool_map.find(T0)) {
            r_prev = *pr;
            mark_cov(T0);
        } else {
            auto ops0 = pool.find_best_ops_for_target(T0, sim_regs, sim_def, 200);
            r_prev = pool.commit_snippet(ops0, T0, true, true, collect_rem(), sim_regs, sim_def, prog);
            mark_cov(T0);
        }

        // 3. Step through remaining cluster targets: T_cur = T_prev + dm * H (+- rem_e)!
        i64 prev_val = T0;
        for (size_t k = 1; k < active.size(); ++k) {
            size_t ti = active[k];
            if (covered[ti]) continue;
            i64 Tcur = uncovered[ti];
            if (pool.pool_map.find(Tcur) != nullptr) {
                mark_cov(Tcur);
                prev_val = Tcur;
                r_prev = *pool.pool_map.find(Tcur);
                continue;
            }

            // Ensure r_prev still holds prev_val
            if (r_prev == INVALID_REG || r_prev == pool.s0 || sim_regs[r_prev] != prev_val) {
                if (const uint8_t* pr = pool.pool_map.find(prev_val)) r_prev = *pr;
            }

            std::vector<Instr> step_ops;
            if (r_prev != INVALID_REG && r_prev != pool.s0 && sim_regs[r_prev] == prev_val &&
                sim_regs[rH] == cl.H) {
                i64 delta = Tcur - prev_val;
                i64 dm = (delta + cl.H / 2) / cl.H;
                i64 rem_e = delta - dm * cl.H;
                if (dm >= 1 && static_cast<i128>(dm) * cl.H <= vl) {
                    i64 step_val = dm * cl.H;
                    pool.ensure_tables();
                    std::vector<Instr> cand;
                    bool ok_step = true;
                    if (dm == 1) {
                        cand.push_back({OP_ADD, r_prev, rH, pool.s0});
                    } else if (const uint8_t* rsv = pool.pool_map.find(step_val)) {
                        cand.push_back({OP_ADD, r_prev, *rsv, pool.s0});
                    } else {
                        uint8_t rdm = pool.s1;
                        if (pool.emit_le2(dm, pool.s1, rdm, cand)) {
                            cand.push_back({OP_MUL, rH, rdm, pool.s0});
                            cand.push_back({OP_ADD, r_prev, pool.s0, pool.s0});
                        } else if (pool.try_emit_cost3(dm, pool.s1, pool.s2, cand)) {
                            cand.push_back({OP_MUL, rH, pool.s1, pool.s0});
                            cand.push_back({OP_ADD, r_prev, pool.s0, pool.s0});
                        } else {
                            ok_step = false;
                        }
                    }
                    if (ok_step && rem_e != 0) {
                        uint8_t re = pool.s1;
                        if (pool.emit_le2(std::llabs(rem_e), pool.s1, re, cand)) {
                            cand.push_back({rem_e > 0 ? OP_ADD : OP_SUB, pool.s0, re, pool.s0});
                        } else {
                            ok_step = false;
                        }
                    }
                    if (ok_step && pool.verify_snippet(cand, Tcur, pool.s0, sim_regs, sim_def)) {
                        step_ops = std::move(cand);
                    }
                }
            }

            // Compare against general pool synthesis when step_ops is empty or > 2 ops
            if (step_ops.empty() || step_ops.size() > 2) {
                auto gen = pool.find_best_ops_for_target(Tcur, sim_regs, sim_def, 180);
                if (!gen.empty() && (step_ops.empty() || gen.size() < step_ops.size())) {
                    step_ops = std::move(gen);
                }
            }

            // Temporarily unpin previous cluster element so only H and current stay hot
            if (r_prev != INVALID_REG && r_prev != rH) pool.pinned_reg[r_prev] = false;
            uint8_t rnew = pool.commit_snippet(step_ops, Tcur, false, (k + 1 < active.size()),
                                               collect_rem(), sim_regs, sim_def, prog);
            mark_cov(Tcur);
            if (rnew != pool.s0 && sim_regs[rnew] == Tcur) {
                prev_val = Tcur;
                r_prev = rnew;
                if (k + 1 < active.size()) pool.pinned_reg[r_prev] = true;
            }
        }
        if (r_prev != INVALID_REG) pool.pinned_reg[r_prev] = false;
        pool.pinned_reg[rH] = false;
        ++clusters_done;
    }

    // Finish any remaining uncovered targets via greedy-cheapest-next StructPool!
    while (rem_cnt > 0) {
        size_t best_ti = M;
        int best_est = INF_COST;
        for (size_t i = 0; i < M; ++i) {
            if (covered[i]) continue;
            int est = pool.quick_estimate_cost(uncovered[i]);
            if (est < best_est) {
                best_est = est;
                best_ti = i;
                if (est == 0) break;
            }
        }
        if (best_ti >= M) break;
        i64 T = uncovered[best_ti];
        auto ops = pool.find_best_ops_for_target(T, sim_regs, sim_def, 200);
        pool.commit_snippet(ops, T, false, false, collect_rem(), sim_regs, sim_def, prog);
        mark_cov(T);
    }

    if (!verify_program(p, prog)) return {};
    return optimize_cse_dce(p, std::move(prog));
}

// Engine B Sub-strategy 2: Full Relation Arborescence (CF Rational + Shifted-GCD + Diff-GCD Hubs +
// Exact Chu-Liu MCA + Min-Liveness Rolling Pool + Live 3-Target Linear Links!)
static std::vector<Instr> solve_engine_b(const Puzzle& p, const std::vector<i64>& uncovered,
                                         const std::vector<std::pair<i64, int>>& fav_primes,
                                         std::vector<StructuralHub>& out_hubs) {
    const size_t M = uncovered.size();
    const i64 vl = p.value_limit;
    if (M == 0 || p.registers < 6) return {};

    std::vector<Instr> best_prog;

    // 1. Discover Difference-GCD hidden affine clusters
    auto affine_clusters = discover_diff_gcd_clusters(uncovered, vl);
    for (const auto& cl : affine_clusters) {
        StructuralHub h;
        h.val = cl.H;
        h.score = cl.est_saving * 10 + static_cast<int>(cl.indices.size()) * 20;
        h.cluster_targets = cl.indices;
        out_hubs.push_back(h);
        if (cl.R >= 100 && cl.indices.size() >= 3) {
            StructuralHub hr;
            hr.val = cl.R;
            hr.score = cl.est_saving * 6;
            hr.cluster_targets = cl.indices;
            out_hubs.push_back(hr);
        }
    }

    // Run Affine-Cluster-First strategy when strong affine cluster exists!
    if (!affine_clusters.empty() && affine_clusters[0].est_saving >= 3) {
        auto aff_cand = run_affine_cluster_first(p, uncovered, affine_clusters, fav_primes);
        if (!aff_cand.empty() && verify_program(p, aff_cand)) {
            best_prog = std::move(aff_cand);
        }
    }

    // 2. Build a compact cost-reference pool for scoring MCA graph edges
    StructPool ref_pool(p, 160, 16, get_thread_r2_table());
    int k_seed = std::min(ref_pool.max_pool - 10, std::max(static_cast<int>(p.starting_values.size()) + 1, 10));
    ref_pool.build_seed(k_seed, std::min<i64>(vl, 150000LL), uncovered, fav_primes);

    // Compute root costs for targets 1..M
    std::vector<RelEdgeSpec> specs;
    std::vector<DirEdge> base_edges;
    std::vector<int> root_cost(M + 1, INF_COST);

    for (size_t i = 0; i < M; ++i) {
        i64 T = uncovered[i];
        int rc = ref_pool.fast_cost_le2(T);
        if (rc > 2) {
            rc = std::max(3, bitlen64(T) / 3 + 2);
            // Better root cost estimate via quick_estimate_cost
            int qe = ref_pool.quick_estimate_cost(T);
            rc = std::min(rc, qe);
        }
        root_cost[i + 1] = rc;
        int sidx = static_cast<int>(specs.size());
        specs.push_back({rc, EK_ROOT, 1, 1, 0, 0});
        base_edges.push_back({0, static_cast<int>(i + 1), rc, sidx});
    }

    // 3. Pairwise directed edges T_j -> T_i (Additive, Multiplicative, Division, CF Rational!)
    std::vector<int> best_in(M + 1, INF_COST);
    for (size_t i = 1; i <= M; ++i) best_in[i] = root_cost[i];

    for (size_t j = 0; j < M; ++j) {
        for (size_t i = 0; i < M; ++i) {
            if (i == j) continue;
            RelEdgeSpec e = find_best_directed_edge(ref_pool, uncovered[j], uncovered[i], root_cost[i + 1]);
            if (e.kind != EK_NONE && e.cost < root_cost[i + 1]) {
                int sidx = static_cast<int>(specs.size());
                specs.push_back(e);
                base_edges.push_back({static_cast<int>(j + 1), static_cast<int>(i + 1), e.cost, sidx});
                if (e.cost < best_in[i + 1]) best_in[i + 1] = e.cost;
            }
        }
    }

    // 4. Discover Shared-GCD / Shifted-GCD virtual hubs (|s1|, |s2| <= 16 for close/small M, <= 6 globally)
    //    plus discovered Diff-GCD H candidates!
    struct VirtHub {
        i64 g = 0;
        int root_c = INF_COST;
        std::vector<std::pair<int, RelEdgeSpec>> in_edges;
        std::vector<std::pair<int, RelEdgeSpec>> out_edges;
        int est_saving = 0;
    };
    std::vector<VirtHub> prof_hubs;
    if (M >= 2) {
        FlatValMap<uint32_t> g_hits;
        g_hits.init(1024);
        std::vector<i64> g_list;
        auto add_g = [&](i64 g, uint32_t w) {
            if (g < 100 || g > vl) return;
            if (ref_pool.pool_map.find(g) != nullptr) return;
            if (std::binary_search(uncovered.begin(), uncovered.end(), g)) return;
            if (uint32_t* cnt = g_hits.find_mut(g)) {
                *cnt += w;
            } else {
                g_hits.insert_if_absent(g, w);
                g_list.push_back(g);
            }
        };

        // Add affine H candidates
        for (const auto& cl : affine_clusters) add_g(cl.H, 6);

        // Pairwise exact GCD and shifted GCD
        const int shift_lim = (M <= 18) ? 16 : 6;
        for (size_t i = 0; i < M; ++i) {
            i64 Ti = uncovered[i];
            for (size_t j = i + 1; j < M; ++j) {
                i64 Tj = uncovered[j];
                // Exact GCD first (high weight!)
                i64 g0 = fast_gcd(Ti, Tj);
                if (g0 >= 100 && g0 < Ti && g0 < Tj) add_g(g0, 4);
                // Shifted GCD
                for (int s1 = -shift_lim; s1 <= shift_lim; ++s1) {
                    i64 a = Ti + s1;
                    if (a < 100) continue;
                    for (int s2 = -shift_lim; s2 <= shift_lim; ++s2) {
                        if (s1 == 0 && s2 == 0) continue;
                        i64 b = Tj + s2;
                        if (b < 100) continue;
                        i64 g = fast_gcd(a, b);
                        if (g >= 100 && g < a && g < b) add_g(g, 1);
                    }
                }
            }
        }

        // Rank and evaluate top 24 virtual hubs
        std::vector<std::pair<double, i64>> ranked;
        ranked.reserve(g_list.size());
        for (i64 g : g_list) {
            uint32_t h = *g_hits.find(g);
            double sc = static_cast<double>(h) * std::log2(static_cast<double>(g));
            if (g >= 1000) sc *= 2.0;
            ranked.push_back({sc, g});
        }
        std::sort(ranked.begin(), ranked.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        std::vector<i64> top_g;
        std::unordered_set<i64> sg;
        for (size_t k = 0; k < ranked.size() && top_g.size() < 18; ++k) {
            if (sg.insert(ranked[k].second).second) top_g.push_back(ranked[k].second);
        }
        std::sort(g_list.begin(), g_list.end(), std::greater<i64>());
        for (size_t k = 0; k < g_list.size() && top_g.size() < 24; ++k) {
            if (sg.insert(g_list[k]).second) top_g.push_back(g_list[k]);
        }

        for (i64 g : top_g) {
            VirtHub vh;
            vh.g = g;
            vh.root_c = std::min(ref_pool.quick_estimate_cost(g), std::max(3, bitlen64(g) / 3 + 2));
            int min_in_g = vh.root_c;

            // Check T_j -> g (division)
            for (size_t j = 0; j < M; ++j) {
                if (uncovered[j] > g && (uncovered[j] % g) == 0) {
                    i64 d = uncovered[j] / g;
                    int cd = coeff_cost_est(ref_pool, d);
                    if (cd + 1 < vh.root_c) {
                        RelEdgeSpec e = {cd + 1, EK_DIV_ORD_A, 1, d, 0, 0};
                        vh.in_edges.push_back({static_cast<int>(j + 1), e});
                        if (e.cost < min_in_g) min_in_g = e.cost;
                    }
                }
            }

            // Check g -> T_i
            int sav = 0;
            std::vector<size_t> cl_idx;
            for (size_t i = 0; i < M; ++i) {
                RelEdgeSpec e = find_best_directed_edge(ref_pool, g, uncovered[i], best_in[i + 1]);
                if (e.kind != EK_NONE && e.cost < best_in[i + 1]) {
                    sav += (best_in[i + 1] - e.cost);
                    vh.out_edges.push_back({static_cast<int>(i + 1), e});
                    cl_idx.push_back(i);
                }
            }
            vh.est_saving = sav - min_in_g;
            if (vh.out_edges.size() >= 2 && vh.est_saving > 0) {
                if (g >= 1000) {
                    out_hubs.push_back({g, vh.est_saving * 12, cl_idx});
                }
                prof_hubs.push_back(std::move(vh));
            }
        }
        std::sort(prof_hubs.begin(), prof_hubs.end(),
                  [](const VirtHub& a, const VirtHub& b) { return a.est_saving > b.est_saving; });
        if (prof_hubs.size() > 12) prof_hubs.resize(12);
    }

    // 5. Solve Exact Chu-Liu MCA + greedy inclusion of profitable virtual hubs!
    auto build_and_solve = [&](const std::vector<int>& active_v,
                               std::vector<RelEdgeSpec>& all_specs) -> McaResult {
        all_specs = specs;
        std::vector<DirEdge> edges = base_edges;
        const int n_nodes = static_cast<int>(M) + 1 + static_cast<int>(active_v.size());
        for (size_t k = 0; k < active_v.size(); ++k) {
            const VirtHub& vh = prof_hubs[active_v[k]];
            int vnode = static_cast<int>(M) + 1 + static_cast<int>(k);
            int rs = static_cast<int>(all_specs.size());
            all_specs.push_back({vh.root_c, EK_ROOT, 1, 1, 0, 0});
            edges.push_back({0, vnode, vh.root_c, rs});
            for (const auto& ie : vh.in_edges) {
                int sidx = static_cast<int>(all_specs.size());
                all_specs.push_back(ie.second);
                edges.push_back({ie.first, vnode, ie.second.cost, sidx});
            }
            for (const auto& oe : vh.out_edges) {
                int sidx = static_cast<int>(all_specs.size());
                all_specs.push_back(oe.second);
                edges.push_back({vnode, oe.first, oe.second.cost, sidx});
            }
        }
        return solve_mca(n_nodes, edges);
    };

    std::vector<int> active_virt;
    std::vector<RelEdgeSpec> final_specs;
    McaResult best_mca = build_and_solve(active_virt, final_specs);

    if (best_mca.valid && !prof_hubs.empty()) {
        std::vector<uint8_t> used_v(prof_hubs.size(), 0);
        for (int round = 0; round < 6; ++round) {
            int best_vi = -1;
            McaResult cand_mca = best_mca;
            std::vector<RelEdgeSpec> cand_specs;
            for (int vi = 0; vi < static_cast<int>(prof_hubs.size()); ++vi) {
                if (used_v[vi]) continue;
                std::vector<int> trial = active_virt;
                trial.push_back(vi);
                std::vector<RelEdgeSpec> ts;
                McaResult m = build_and_solve(trial, ts);
                if (m.valid && m.total_cost < cand_mca.total_cost) {
                    best_vi = vi;
                    cand_mca = std::move(m);
                    cand_specs = std::move(ts);
                }
            }
            if (best_vi < 0) break;
            used_v[best_vi] = 1;
            active_virt.push_back(best_vi);
            best_mca = std::move(cand_mca);
            final_specs = std::move(cand_specs);
        }
        // Prune 0-child virtual hubs
        std::vector<int> kept;
        for (size_t k = 0; k < active_virt.size(); ++k) {
            int vnode = static_cast<int>(M) + 1 + static_cast<int>(k);
            bool has_c = false;
            for (int u = 1; u < static_cast<int>(best_mca.parent.size()); ++u) {
                if (best_mca.parent[u] == vnode) {
                    has_c = true;
                    break;
                }
            }
            if (has_c) kept.push_back(active_virt[k]);
        }
        if (kept.size() != active_virt.size()) {
            active_virt = std::move(kept);
            best_mca = build_and_solve(active_virt, final_specs);
        }
    }

    // 6. Emit the Chu-Liu Arborescence in min-liveness topological order onto live rolling StructPool!
    if (best_mca.valid) {
        const int N = static_cast<int>(M) + 1 + static_cast<int>(active_virt.size());
        std::vector<i64> node_val(N, 0);
        std::vector<bool> is_virt(N, false);
        for (size_t i = 0; i < M; ++i) node_val[i + 1] = uncovered[i];
        for (size_t k = 0; k < active_virt.size(); ++k) {
            node_val[M + 1 + k] = prof_hubs[active_virt[k]].g;
            is_virt[M + 1 + k] = true;
        }

        std::vector<std::vector<int>> children(N);
        for (int v = 1; v < N; ++v) children[best_mca.parent[v]].push_back(v);
        std::vector<int> subtree_sz(N, 1);
        std::function<int(int)> calc_sub = [&](int u) -> int {
            int s = 1;
            for (int c : children[u]) s += calc_sub(c);
            subtree_sz[u] = s;
            return s;
        };
        calc_sub(0);
        std::vector<int> rem_ch(N, 0);
        for (int u = 0; u < N; ++u) rem_ch[u] = static_cast<int>(children[u].size());

        StructPool pool(p, 160, 18, get_thread_r2_table());
        pool.build_seed(k_seed, std::min<i64>(vl, 150000LL), uncovered, fav_primes);
        std::vector<Instr> prog = pool.init_ops;
        i64 sim_regs[64];
        uint8_t sim_def[64];
        std::memset(sim_regs, 0, sizeof(sim_regs));
        std::memset(sim_def, 0, sizeof(sim_def));
        for (size_t i = 0; i < p.starting_values.size(); ++i) {
            sim_regs[i] = p.starting_values[i];
            sim_def[i] = 1;
        }

        std::vector<uint8_t> covered(M, 0);
        auto mark_cov = [&](i64 v) {
            auto it = std::lower_bound(uncovered.begin(), uncovered.end(), v);
            if (it != uncovered.end() && *it == v) covered[static_cast<size_t>(it - uncovered.begin())] = 1;
        };
        for (const Instr& ins : prog) {
            i64 rv = 0;
            eval_op_safe(ins.op, sim_regs[ins.i], sim_regs[ins.j], vl, rv);
            sim_regs[ins.d] = rv;
            sim_def[ins.d] = 1;
            mark_cov(rv);
        }

        std::vector<int> reg_of(N, -1);
        std::vector<int> ready(children[0].begin(), children[0].end());

        auto refresh_pins = [&]() {
            std::memset(pool.pinned_reg, 0, sizeof(pool.pinned_reg));
            for (int u = 1; u < N; ++u) {
                if (reg_of[u] >= 0 && rem_ch[u] > 0) pool.pinned_reg[reg_of[u]] = true;
            }
        };

        while (!ready.empty()) {
            size_t pick = 0;
            auto prio = [&](int v) -> std::tuple<int, int, int> {
                int par = best_mca.parent[v];
                bool leaf = (rem_ch[v] == 0);
                bool par_die = (par > 0 && reg_of[par] >= 0 && rem_ch[par] == 1);
                if (leaf && !is_virt[v] && covered[v - 1]) return {0, 0, 0};
                if (leaf && par_die) return {1, 0, subtree_sz[v]};
                if (leaf) return {2, par > 0 ? rem_ch[par] : 999, subtree_sz[v]};
                if (par_die) return {3, 0, subtree_sz[v]};
                return {4, par > 0 ? rem_ch[par] : 999, subtree_sz[v]};
            };
            auto bk = prio(ready[0]);
            for (size_t i = 1; i < ready.size(); ++i) {
                auto k = prio(ready[i]);
                if (k < bk) {
                    bk = k;
                    pick = i;
                }
            }
            int v = ready[pick];
            ready[pick] = ready.back();
            ready.pop_back();

            int par = best_mca.parent[v];
            bool leaf = (rem_ch[v] == 0);
            i64 val = node_val[v];

            if (const uint8_t* pr = pool.pool_map.find(val)) {
                reg_of[v] = *pr;
                if (!is_virt[v]) mark_cov(val);
                --rem_ch[par];
                refresh_pins();
                for (int c : children[v]) ready.push_back(c);
                continue;
            }
            if (leaf && !is_virt[v] && covered[v - 1]) {
                --rem_ch[par];
                refresh_pins();
                for (int c : children[v]) ready.push_back(c);
                continue;
            }

            // Candidate 1: MCA edge from live parent (if parent != 0 and live)
            std::vector<Instr> chosen;
            if (par > 0 && reg_of[par] >= 0 && sim_regs[reg_of[par]] == node_val[par]) {
                const RelEdgeSpec& espec = final_specs[best_mca.in_spec_idx[v]];
                chosen = emit_rel_edge_snippet(pool, espec, static_cast<uint8_t>(reg_of[par]), val,
                                               sim_regs, sim_def);
            }

            // Candidate 2: Direct synthesis from live rolling StructPool (includes live 3-target linear links
            // a*P1 +- b*P2 +- e, CF rational links, Pollard's Rho, and beam!)
            if (chosen.empty() || chosen.size() > 2) {
                auto direct = pool.find_best_ops_for_target(val, sim_regs, sim_def,
                                                            chosen.empty() ? -1 : 120);
                if (!direct.empty() && (chosen.empty() || direct.size() < chosen.size())) {
                    chosen = std::move(direct);
                }
            }

            std::vector<i64> rem_t;
            for (size_t i = 0; i < M; ++i)
                if (!covered[i]) rem_t.push_back(uncovered[i]);

            // Unpin dying parent BEFORE committing so commit_snippet can reuse its register if pool is full!
            --rem_ch[par];
            refresh_pins();

            uint8_t rdst = pool.commit_snippet(chosen, val, is_virt[v] || rem_ch[v] >= 2, !leaf,
                                               rem_t, sim_regs, sim_def, prog);
            if (rdst != pool.s0 && sim_regs[rdst] == val) {
                reg_of[v] = rdst;
                for (int u = 1; u < N; ++u) {
                    if (u != v && reg_of[u] == rdst && node_val[u] != val) reg_of[u] = -1;
                }
            }
            mark_cov(val);
            for (size_t i = 0; i < M; ++i) {
                if (!covered[i] && pool.pool_map.find(uncovered[i]) != nullptr) covered[i] = 1;
            }
            refresh_pins();
            for (int c : children[v]) ready.push_back(c);
        }

        // Cover any remaining uncovered targets (safety net)
        std::memset(pool.pinned_reg, 0, sizeof(pool.pinned_reg));
        for (size_t i = 0; i < M; ++i) {
            if (covered[i]) continue;
            std::vector<i64> rem_t;
            for (size_t k = 0; k < M; ++k)
                if (!covered[k]) rem_t.push_back(uncovered[k]);
            auto ops = pool.find_best_ops_for_target(uncovered[i], sim_regs, sim_def, 200);
            pool.commit_snippet(ops, uncovered[i], false, false, rem_t, sim_regs, sim_def, prog);
            mark_cov(uncovered[i]);
        }

        if (verify_program(p, prog)) {
            prog = optimize_cse_dce(p, std::move(prog));
            if (best_prog.empty() || prog.size() < best_prog.size()) {
                best_prog = std::move(prog);
            }
        }
    }

    return best_prog;
}

// ---------- ENGINE C: Hybrid Structure-Seeded Growing Pool ----------

static std::vector<Instr> run_pool_basin(const Puzzle& p, const std::vector<i64>& uncovered,
                                         int k_seed, i64 max_d,
                                         const std::vector<std::pair<i64, int>>& fav_primes,
                                         const std::vector<StructuralHub>& inject_hubs,
                                         bool ascending_order, size_t cap_ops) {
    const size_t M = uncovered.size();
    const i64 vl = p.value_limit;
    StructPool pool(p, 180, 18, get_thread_r2_table());
    pool.build_seed(k_seed, max_d, uncovered, fav_primes);

    std::vector<Instr> prog = pool.init_ops;
    i64 sim_regs[64];
    uint8_t sim_def[64];
    std::memset(sim_regs, 0, sizeof(sim_regs));
    std::memset(sim_def, 0, sizeof(sim_def));
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        sim_regs[i] = p.starting_values[i];
        sim_def[i] = 1;
    }

    std::vector<uint8_t> covered(M, 0);
    size_t rem_cnt = M;
    auto mark_cov = [&](i64 v) {
        auto it = std::lower_bound(uncovered.begin(), uncovered.end(), v);
        if (it != uncovered.end() && *it == v) {
            size_t idx = static_cast<size_t>(it - uncovered.begin());
            if (!covered[idx]) {
                covered[idx] = 1;
                --rem_cnt;
            }
        }
    };
    for (const Instr& ins : prog) {
        i64 rv = 0;
        eval_op_safe(ins.op, sim_regs[ins.i], sim_regs[ins.j], vl, rv);
        sim_regs[ins.d] = rv;
        sim_def[ins.d] = 1;
        mark_cov(rv);
    }

    auto collect_rem = [&]() -> std::vector<i64> {
        std::vector<i64> r;
        r.reserve(rem_cnt);
        for (size_t i = 0; i < M; ++i)
            if (!covered[i]) r.push_back(uncovered[i]);
        return r;
    };

    // Inject top discovered structural hubs & solve their clusters first!
    for (const auto& hub : inject_hubs) {
        if (rem_cnt == 0 || prog.size() + rem_cnt >= cap_ops + 8) break;
        size_t uncov_cl = 0;
        for (size_t ti : hub.cluster_targets)
            if (ti < M && !covered[ti]) ++uncov_cl;
        if (uncov_cl < 2) continue;

        if (pool.pool_map.find(hub.val) == nullptr) {
            auto hops = pool.find_best_ops_for_target(hub.val, sim_regs, sim_def, 200);
            if (!hops.empty() && prog.size() + hops.size() + rem_cnt < cap_ops + 8) {
                pool.commit_snippet(hops, hub.val, true, true, collect_rem(), sim_regs, sim_def, prog);
                mark_cov(hub.val);
            }
        }
        // Solve cluster targets greedily while hub is hot
        while (true) {
            size_t bti = M;
            int best_e = INF_COST;
            for (size_t ti : hub.cluster_targets) {
                if (ti >= M || covered[ti]) continue;
                int e = pool.quick_estimate_cost(uncovered[ti]);
                if (e < best_e) {
                    best_e = e;
                    bti = ti;
                    if (e == 0) break;
                }
            }
            if (bti >= M) break;
            if (prog.size() + rem_cnt >= cap_ops + 8) return {};
            auto ops = pool.find_best_ops_for_target(uncovered[bti], sim_regs, sim_def, -1);
            pool.commit_snippet(ops, uncovered[bti], false, false, collect_rem(), sim_regs, sim_def, prog);
            mark_cov(uncovered[bti]);
            for (size_t k = 0; k < M; ++k) {
                if (!covered[k] && pool.pool_map.find(uncovered[k]) != nullptr) mark_cov(uncovered[k]);
            }
        }
    }

    // Solve remaining targets
    size_t asc_cur = 0;
    while (rem_cnt > 0) {
        if (prog.size() + rem_cnt >= cap_ops + 8) return {};
        size_t chosen_ti = M;
        if (ascending_order) {
            while (asc_cur < M && covered[asc_cur]) ++asc_cur;
            if (asc_cur >= M) break;
            chosen_ti = asc_cur;
        } else {
            int best_e = INF_COST;
            for (size_t i = 0; i < M; ++i) {
                if (covered[i]) continue;
                int e = pool.quick_estimate_cost(uncovered[i]);
                if (e < best_e) {
                    best_e = e;
                    chosen_ti = i;
                    if (e == 0) break;
                }
            }
            if (chosen_ti >= M) break;
        }
        auto ops = pool.find_best_ops_for_target(uncovered[chosen_ti], sim_regs, sim_def, -1);
        pool.commit_snippet(ops, uncovered[chosen_ti], false, false, collect_rem(), sim_regs, sim_def, prog);
        mark_cov(uncovered[chosen_ti]);
        for (size_t k = 0; k < M; ++k) {
            if (!covered[k] && pool.pool_map.find(uncovered[k]) != nullptr) mark_cov(uncovered[k]);
        }
    }

    if (!verify_program(p, prog)) return {};
    return optimize_cse_dce(p, std::move(prog));
}

static std::vector<Instr> solve_engine_c(const Puzzle& p, const std::vector<i64>& uncovered,
                                         const std::vector<StructuralHub>& all_hubs,
                                         const std::vector<std::pair<i64, int>>& fav_primes,
                                         size_t current_best_ops) {
    if (uncovered.empty() || p.registers < 6) return {};
    const i64 vl = p.value_limit;
    const i64 max_t = uncovered.back();
    const int min_K = static_cast<int>(p.starting_values.size()) + 1;
    const int max_K = p.registers - 3;

    // Deduplicate and pick top 3 structural hubs
    std::vector<StructuralHub> top_hubs = all_hubs;
    std::sort(top_hubs.begin(), top_hubs.end(),
              [](const StructuralHub& a, const StructuralHub& b) { return a.score > b.score; });
    std::vector<StructuralHub> uniq_hubs;
    std::unordered_set<i64> seen_hv;
    for (const auto& h : top_hubs) {
        if (h.val >= 64 && h.val <= vl && seen_hv.insert(h.val).second) {
            uniq_hubs.push_back(h);
            if (uniq_hubs.size() >= 3) break;
        }
    }

    std::vector<Instr> best;
    size_t cap = current_best_ops;
    auto try_run = [&](int k_raw, i64 md_raw, const std::vector<StructuralHub>& hubs, bool asc) {
        int ck = std::max(min_K, std::min(max_K, k_raw));
        i64 md = std::max<i64>(2, std::min(vl, std::min(max_t, md_raw)));
        auto cand = run_pool_basin(p, uncovered, ck, md, fav_primes, hubs, asc, cap);
        if (!cand.empty() && cand.size() < cap && verify_program(p, cand)) {
            cap = cand.size();
            best = std::move(cand);
        }
    };

    // Basin 1: Structure-seeded (top hubs + frequent primes, greedy)
    if (!uniq_hubs.empty()) {
        try_run(12, 200000LL, uniq_hubs, false);
    }
    // Basin 2: Prime-biased compact seed (greedy)
    std::vector<StructuralHub> no_hubs;
    try_run(12, 200000LL, no_hubs, false);
    // Basin 3: Larger diverse seed (greedy)
    try_run(18, 600000LL, no_hubs, false);
    // Basin 4: Compact ascending basin (great for structured growing scales)
    if (uncovered.size() > 1) {
        try_run(8, 50000LL, uniq_hubs, true);
    }

    return best;
}

// ---------- Top-Level Puzzle Solver (Solver #8: cpp_struct_dag) ----------

static std::vector<Instr> solve_puzzle(const Puzzle& p) {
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

    // Guaranteed-valid fallback
    std::vector<Instr> best_prog = optimize_cse_dce(p, solve_baseline_fallback(p, uncovered));
    bool has_best = verify_program(p, best_prog);

    auto consider = [&](std::vector<Instr>&& cand) {
        if (cand.empty()) return;
        cand = optimize_cse_dce(p, std::move(cand));
        if ((!has_best || cand.size() < best_prog.size()) && verify_program(p, cand)) {
            best_prog = std::move(cand);
            has_best = true;
        }
    };

    // Exact tiny BFS (max_target <= 256, n_targets <= 8)
    if (uncovered.back() <= 256 && uncovered.size() <= 8) {
        consider(solve_tiny_bfs(p, uncovered));
        if (p.value_limit <= 32 && uncovered.size() <= 6 && has_best && best_prog.size() <= 7) {
            return best_prog;
        }
    }

    const int R = p.registers;
    const bool has_one = std::binary_search(sv_sorted.begin(), sv_sorted.end(), 1LL);
    const int min_K = static_cast<int>(sv_sorted.size()) + (has_one ? 0 : 1);
    if (R < 6 || R > 62 || min_K > R - 3) {
        return best_prog;
    }

    std::vector<StructuralHub> discovered_hubs;
    std::vector<std::pair<i64, int>> fav_primes;

    // Engine A: Global Multiplicative Exponent-Vector CSE + Factor DAG
    consider(solve_engine_a(p, uncovered, discovered_hubs, fav_primes));

    // Engine B: Difference-GCD Affine + CF Rational + 3-Target Linear Arborescence
    consider(solve_engine_b(p, uncovered, fav_primes, discovered_hubs));

    // Engine C: Hybrid Structure-Seeded Growing Pool
    size_t cur_cap = has_best ? best_prog.size() : static_cast<size_t>(MAX_INSTRUCTIONS + 1);
    consider(solve_engine_c(p, uncovered, discovered_hubs, fav_primes, cur_cap));

    return best_prog;
}

// ---------- Minimal Zero-Dependency JSONL Parser & Serializer ----------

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
