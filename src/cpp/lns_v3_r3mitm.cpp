// OpenMP-parallel C++17 LNS v3 Post-Optimizer (2-Branch R3 Two-Pointer Meet-in-the-Middle)
// for Santa 2026 - The Elf Calculator:
//   - Strict __int128 arithmetic safety, exact internal self-verifier, strict monotonicity
//   - RAM-safe OpenMP thread cap (<= 8 threads) + --r3-cap (default 6,000,000 u64s = 48 MB/thread)
//   - Exact 3-scratch (s0, s1, s2) R3 value generator (V U R1 U R2 U (R1 op R1) U (R2 op V))
//     with stratified bit-scale coverage, 4-pass 16-bit LSB radix sort, and 100% exact reconstruct_le_3
//   - 2-Branch R3 Two-Pointer MITM Engine:
//       * 0..5 ops: V, R1, R2, R3, R3 op V (4-op), R3 op R1 (5-op)
//       * 6 ops: R2 op R3 (+ simultaneous 7-op +- V_snap crossing)
//       * 7/8/9 ops: R3 + R3, R3 - R3, R3 * R3 two-pointer scans with simultaneous 64 KB L1-Bloom
//                    crossing checks for +- V_snap (8-op) and +- R1 (9-op)
//       * 8 ops (when best > 7): Scaled linear X +- c*Y, exact-division (X +- Y)/d,
//                    exact-divisor (X +- Y)*d, large-shift (X +- Y) +- c
//   - Mode 1: Multi-round Zero-Setup SSA Leaf-Batch LNS with Pass 1 (CSE/DCE/Resched/Peephole)
//             and exact full + partial batch commit safety
//   - Mode 2: Scale-Engineered Anti-Collision Standalone R3-MITM Basin Restart (K=38, 44)
//             for heavy puzzles (cur_len >= 100) with fast target-link & backward beam fallback
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/lns_v3_r3mitm.cpp -o bin/lns_v3_r3mitm.exe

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

struct V3Config {
    int max_rounds = 3;
    double time_per_puzzle = 8.0;
    size_t r3_cap = 6000000;
    int beam_w = 300;
    int threads = 0;  // 0 = auto min(omp_get_max_threads(), 8)
    int mode2_min_len = 100;
    u64 seed = 20261217ULL;
    bool enable_mode1 = true;
    bool enable_mode2 = true;
    bool mitm_only = false;
    bool debug_stats = false;
};

// ---------- Fast Math & Bit Helpers ----------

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

static inline int bitlen64(u64 x) {
    if (x == 0) return 0;
    return 64 - __builtin_clzll(x);
}

static inline int bitlen_i64(i64 x) {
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

// ---------- Fast 4-Pass 16-bit LSB Radix Sort for uint64_t ----------

static void radix_sort_dedup_u64(std::vector<u64>& a, std::vector<u64>& tmp) {
    const size_t n = a.size();
    if (n <= 1) return;
    if (n <= 4096) {
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
        return;
    }

    u64 or_all = 0;
    for (size_t i = 0; i < n; ++i) or_all |= a[i];

    tmp.resize(n);
    std::vector<uint32_t> cnt(65536);

    u64* src = a.data();
    u64* dst = tmp.data();
    int passes = 0;

    for (int shift = 0; shift < 64; shift += 16) {
        if (((or_all >> shift) & 0xFFFFULL) == 0ULL) continue;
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
            u64 v = src[i];
            dst[cnt[(v >> shift) & 0xFFFFU]++] = v;
        }
        std::swap(src, dst);
        ++passes;
    }

    if (passes & 1) {
        a.swap(tmp);
    }

    // In-place deduplication
    size_t w = 1;
    u64 prev = a[0];
    for (size_t i = 1; i < n; ++i) {
        u64 v = a[i];
        if (v != prev) {
            a[w++] = v;
            prev = v;
        }
    }
    a.resize(w);
}

// ---------- FastDiv, FlatValMap, GenValSet ----------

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
    size_t count = 0;
    size_t max_entries = 0;
    uint32_t cur_gen = 1;

    void init(size_t cap_pow2 = 262144) {
        keys.assign(cap_pow2, 0);
        gens.assign(cap_pow2, 0);
        mask = cap_pow2 - 1;
        count = 0;
        max_entries = cap_pow2 / 2;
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
        if (count >= max_entries) return false;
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

static bool simulate_end_state(const Puzzle& p, const std::vector<Instr>& prog,
                               i64 out_regs[64], uint8_t out_def[64]) {
    const int R = p.registers;
    if (R <= 0 || R > 64 || static_cast<int>(p.starting_values.size()) > R) return false;
    std::memset(out_regs, 0, 64 * sizeof(i64));
    std::memset(out_def, 0, 64 * sizeof(uint8_t));
    for (size_t idx = 0; idx < p.starting_values.size(); ++idx) {
        out_regs[idx] = p.starting_values[idx];
        out_def[idx] = 1;
    }
    for (const auto& ins : prog) {
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return false;
        if (!out_def[ins.i] || !out_def[ins.j]) return false;
        i64 rv = 0;
        if (!safe_eval_op(ins.op, out_regs[ins.i], out_regs[ins.j], p.value_limit, rv)) return false;
        out_regs[ins.d] = rv;
        out_def[ins.d] = 1;
    }
    return true;
}

// Verify a candidate snippet starting from (regs_in, def_in) writes ONLY to allowed scratch regs
// and produces target_val (returning true iff valid and target_val is hit).
static bool verify_scratch_snippet(const i64 regs_in[64], const uint8_t def_in[64],
                                   int R, i64 vl, u64 scratch_mask,
                                   const std::vector<Instr>& ops, i64 target_val) {
    i64 regs[64];
    uint8_t def[64];
    std::memcpy(regs, regs_in, sizeof(regs));
    std::memcpy(def, def_in, sizeof(def));

    bool hit = false;
    for (int r = 0; r < R; ++r) {
        if (def[r] && regs[r] == target_val) hit = true;
    }
    for (const auto& ins : ops) {
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return false;
        if (((scratch_mask >> ins.d) & 1ULL) == 0ULL) return false;
        if (!def[ins.i] || !def[ins.j]) return false;
        i64 rv = 0;
        if (!safe_eval_op(ins.op, regs[ins.i], regs[ins.j], vl, rv)) return false;
        regs[ins.d] = rv;
        def[ins.d] = 1;
        if (rv == target_val) hit = true;
    }
    return hit;
}

// ---------- Pass 1: Backward DCE, Live-Reg CSE, SSA CSE + Rescheduling, Peephole ----------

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
                                                i64 excl) {
    std::vector<i64> ex = {excl};
    return run_dce_excluding_set(p, prog, ex, nullptr);
}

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

static bool allocate_ssa_lazy(const Puzzle& p, const std::vector<SsaNode>& nodes,
                              const std::vector<int>& kept_order,
                              std::vector<Instr>& out_prog,
                              const std::vector<i64>* pin_vals_to_end = nullptr) {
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

    // Optionally pin one producing SSA node for each value in `pin_vals_to_end` to stay live at end!
    if (pin_vals_to_end != nullptr && !pin_vals_to_end->empty()) {
        for (i64 pv : *pin_vals_to_end) {
            int chosen = -1;
            // Prefer latest producing node in kept_order (shortest live range!), else starting value.
            for (int pos = M - 1; pos >= 0; --pos) {
                int u = kept_order[pos];
                if (nodes[u].val == pv) {
                    chosen = u;
                    break;
                }
            }
            if (chosen < 0) {
                for (int r = 0; r < n_sv; ++r) {
                    if (nodes[r].val == pv) {
                        chosen = r;
                        break;
                    }
                }
            }
            if (chosen >= 0) {
                last_use[chosen] = M + 1;  // Strictly > any pos in 0..M-1 -> never evicted!
            }
        }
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

static std::vector<Instr> repack_program_diverse_end(const Puzzle& p, const std::vector<Instr>& prog,
                                                     const std::vector<i64>& excluded_sorted) {
    if (prog.empty()) return prog;
    std::vector<SsaNode> nodes;
    if (!extract_ssa_dag(p, prog, nodes)) return prog;
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int N = static_cast<int>(nodes.size());
    std::vector<int> order;
    order.reserve(static_cast<size_t>(N - n_sv));
    for (int u = n_sv; u < N; ++u) order.push_back(u);

    std::vector<Instr> cand;
    if (!allocate_ssa_lazy(p, nodes, order, cand)) return prog;
    if (cand.size() > prog.size()) return prog;
    if (excluded_sorted.empty()) {
        if (!verify_program(p, cand)) return prog;
    } else {
        if (!verify_program_excluding_set(p, cand, excluded_sorted)) return prog;
    }
    return cand;
}

static std::vector<Instr> run_ssa_cse(const Puzzle& p, const std::vector<Instr>& prog) {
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

    auto try_compile_remap = [&](const std::vector<int>& canon) {
        std::vector<SsaNode> remapped = raw_nodes;
        for (int u = n_sv; u < N; ++u) {
            remapped[u].in_a = canon[remapped[u].in_a];
            remapped[u].in_b = canon[remapped[u].in_b];
        }

        std::vector<std::vector<int>> occ(NT);
        std::vector<uint8_t> covered_sv(NT, 0);
        for (int u = 0; u < N; ++u) {
            if (canon[u] != u || !remapped[u].is_target) continue;
            auto it = std::lower_bound(uniq_targets.begin(), uniq_targets.end(), remapped[u].val);
            if (it != uniq_targets.end() && *it == remapped[u].val) {
                size_t ti = static_cast<size_t>(it - uniq_targets.begin());
                if (u < n_sv) covered_sv[ti] = 1;
                else occ[ti].push_back(u);
            }
        }

        std::vector<uint8_t> needed(N, 0);
        auto propagate = [&]() {
            for (int u = N - 1; u >= n_sv; --u) {
                if (!needed[u]) continue;
                if (remapped[u].in_a >= 0) needed[remapped[u].in_a] = 1;
                if (remapped[u].in_b >= 0) needed[remapped[u].in_b] = 1;
            }
        };

        for (size_t ti = 0; ti < NT; ++ti) {
            if (covered_sv[ti]) continue;
            if (occ[ti].empty()) return;
            needed[occ[ti][0]] = 1;
        }
        propagate();

        std::vector<int> kept_order;
        kept_order.reserve(L);
        for (int u = n_sv; u < N; ++u) {
            if (needed[u] && canon[u] == u) kept_order.push_back(u);
        }
        if (kept_order.size() >= best_out.size()) return;

        std::vector<Instr> cand;
        if (allocate_ssa_lazy(p, remapped, kept_order, cand)) {
            accept_if_shorter(p, best_out, cand);
        }
    };

    // Full Global SSA Value CSE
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

    // Distance-limited SSA CSE fallback
    if (best_out.size() == prog.size()) {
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
                if (best_out.size() < prog.size()) break;
            }
        }
    }

    return best_out;
}

static std::vector<Instr> run_peephole(const Puzzle& p, const std::vector<Instr>& prog) {
    const int R = p.registers;
    if (prog.size() < 2 || R <= 0 || R > 64) return prog;

    std::vector<i64> uniq_targets = p.targets;
    std::sort(uniq_targets.begin(), uniq_targets.end());
    uniq_targets.erase(std::unique(uniq_targets.begin(), uniq_targets.end()), uniq_targets.end());

    std::vector<Instr> cur = prog;
    bool improved = true;
    int passes = 0;

    while (improved && passes < 4) {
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

                // 1-op replacement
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

                // 2-op replacement for gsz >= 3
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
                                    op1 = OP_ADD; ra = r_a; rb = *pr; return true;
                                }
                            }
                            if (w128 + a <= vl128) {
                                if (const uint8_t* pr = av_map.find(w + a)) {
                                    op1 = OP_SUB; ra = *pr; rb = r_a; return true;
                                }
                            }
                            if (a > w) {
                                if (const uint8_t* pr = av_map.find(a - w)) {
                                    op1 = OP_SUB; ra = r_a; rb = *pr; return true;
                                }
                            }
                            if (a >= 2 && (w % a) == 0) {
                                if (const uint8_t* pr = av_map.find(w / a)) {
                                    op1 = OP_MUL; ra = r_a; rb = *pr; return true;
                                }
                            }
                            if (a >= 2 && w128 * a <= vl128) {
                                if (const uint8_t* pr = av_map.find(static_cast<i64>(w128 * a))) {
                                    op1 = OP_DIV; ra = *pr; rb = r_a; return true;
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

                    if ((target_v & 1LL) == 0 && target_v >= 2)
                        try_r2_cand(target_v >> 1, OP_ADD, 0, true, false);
                    if (!found_2 && target_v >= 4) {
                        i64 sr = exact_isqrt(target_v);
                        if (static_cast<i128>(sr) * sr == static_cast<i128>(target_v))
                            try_r2_cand(sr, OP_MUL, 0, true, false);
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

static std::vector<Instr> run_pass1(const Puzzle& p, const std::vector<Instr>& prog) {
    std::vector<Instr> cur = prog;
    for (int iter = 0; iter < 4; ++iter) {
        size_t before = cur.size();
        cur = run_dce(p, cur);
        cur = run_live_reg_cse(p, cur);
        cur = run_dce(p, cur);
        {
            auto ssa_cand = run_ssa_cse(p, cur);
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

// ---------- Epoch-Stamped 1M-slot R2Table & Thread-Local R3 Workspace ----------

struct R1Entry {
    uint8_t op;
    uint8_t ra;
    uint8_t rb;
};

struct R2Table {
    static constexpr size_t CAP = 1048576;        // 2^20 slots * 16 B = 16 MB
    static constexpr size_t MASK = CAP - 1;
    static constexpr size_t MAX_ENTRIES = 524288; // 2^19 max entries
    static constexpr size_t BLOOM_WORDS = 32768;  // 256 KB blocked Bloom for R2
    static constexpr size_t BLOOM_MASK = BLOOM_WORDS - 1;

    struct Slot {
        u64 val;
        uint32_t recipe;
        uint32_t epoch;
    };

    std::vector<Slot> slots;
    std::vector<u64> bloom;
    std::vector<u64> r2_vals;  // Exact list of all inserted R2 values
    uint32_t cur_epoch = 1;
    size_t count = 0;
    size_t active_cap = MAX_ENTRIES;
    u64 max_val = 0;
    bool full = false;

    void ensure_init() {
        if (slots.empty()) {
            slots.resize(CAP);
            std::memset(slots.data(), 0, CAP * sizeof(Slot));
            bloom.assign(BLOOM_WORDS, 0ULL);
            r2_vals.reserve(MAX_ENTRIES);
            cur_epoch = 1;
        }
    }

    void clear(size_t entry_cap = MAX_ENTRIES) {
        ensure_init();
        ++cur_epoch;
        if (cur_epoch == 0) {
            std::memset(slots.data(), 0, CAP * sizeof(Slot));
            cur_epoch = 1;
        }
        std::memset(bloom.data(), 0, BLOOM_WORDS * sizeof(u64));
        r2_vals.clear();
        count = 0;
        active_cap = std::min(entry_cap, MAX_ENTRIES);
        max_val = 0;
        full = false;
    }

    inline bool insert_if_absent(u64 uk, uint32_t recipe) {
        if (count >= active_cap) {
            full = true;
            return false;
        }
        const u64 h = splitmix64(uk);
        size_t idx = static_cast<size_t>(h) & MASK;
        while (true) {
            Slot& s = slots[idx];
            if (s.epoch != cur_epoch) {
                s.val = uk;
                s.recipe = recipe;
                s.epoch = cur_epoch;
                ++count;
                r2_vals.push_back(uk);
                if (uk > max_val) max_val = uk;
                bloom[(h >> 18) & BLOOM_MASK] |=
                    (1ULL << (h & 63U)) | (1ULL << ((h >> 6) & 63U)) | (1ULL << ((h >> 12) & 63U));
                if (count >= active_cap) full = true;
                return true;
            }
            if (s.val == uk) return false;
            idx = (idx + 1) & MASK;
        }
    }

    inline bool find(u64 uk, uint32_t& out_recipe) const {
        if (uk < 1 || uk > max_val) return false;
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
};

// Thread-local reusable memory workspace (keeps RAM strictly bounded and avoids repeated allocs)
struct R3Workspace {
    R2Table r2;
    std::vector<u64> S;
    std::vector<u64> radix_tmp;
    GenValSet beam_seen;

    void ensure_init(size_t r3_cap) {
        r2.ensure_init();
        if (S.capacity() < r3_cap) S.reserve(r3_cap);
        if (radix_tmp.capacity() < r3_cap) radix_tmp.reserve(r3_cap);
        if (beam_seen.keys.empty()) beam_seen.init(262144);
    }
};

static R3Workspace& get_thread_workspace(size_t r3_cap) {
    static thread_local R3Workspace ws;
    ws.ensure_init(r3_cap);
    return ws;
}

// ---------- Exact 3-Scratch R3 MITM Engine ----------

struct R3MitmEngine {
    static constexpr size_t VR1_BLOOM_WORDS = 8192;  // 64 KB L1-resident blocked Bloom for V U R1
    static constexpr size_t VR1_BLOOM_MASK = VR1_BLOOM_WORDS - 1;

    int R = 48;
    i64 vl = 0;
    uint8_t s0 = 0, s1 = 1, s2 = 2;
    u64 scratch_mask = 0;

    i64 base_regs[64];
    uint8_t base_def[64];

    // Read-only V_snap (<= 45 registers, strictly disjoint from {s0, s1, s2})
    std::vector<i64> pvals;
    std::vector<uint8_t> pregs;
    std::vector<FastDiv> pfast;
    FlatValMap<uint8_t> v_map;
    u64 v_max = 0;

    // Exact R1 = V_snap op V_snap (disjoint from V_snap)
    std::vector<i64> r1_vals;
    std::vector<R1Entry> r1_entries;
    std::vector<FastDiv> r1_fast;
    FlatValMap<uint16_t> r1_map;
    u64 r1_max = 0;

    // Compact 64 KB L1-resident blocked Bloom filter indexing V_snap U R1
    std::array<u64, VR1_BLOOM_WORDS> vr1_bloom;
    u64 vr1_max = 0;

    // Sorted multipliers / small divisors / large shifts from V_snap
    std::vector<uint8_t> mult_c_slots;    // up to 32 best multipliers c >= 2
    std::vector<uint8_t> small_d_slots;   // up to 12 small divisors 2 <= d <= 64
    std::vector<uint8_t> large_c_slots;   // up to 12 largest values in V_snap
    std::vector<uint8_t> all_ge2_slots;   // all V_snap slots with val >= 2

    R3Workspace* ws = nullptr;

    inline void vr1_bloom_add(u64 v) {
        if (v < 1) return;
        const u64 h = splitmix64(v);
        vr1_bloom[(h >> 18) & VR1_BLOOM_MASK] |=
            (1ULL << (h & 63U)) | (1ULL << ((h >> 6) & 63U)) | (1ULL << ((h >> 12) & 63U));
        if (v > vr1_max) vr1_max = v;
    }

    inline bool vr1_bloom_may_contain(u64 v) const {
        if (v < 1 || v > vr1_max) return false;
        const u64 h = splitmix64(v);
        const u64 pat =
            (1ULL << (h & 63U)) | (1ULL << ((h >> 6) & 63U)) | (1ULL << ((h >> 12) & 63U));
        return (vr1_bloom[(h >> 18) & VR1_BLOOM_MASK] & pat) == pat;
    }

    inline bool in_v_or_r1(u64 v) const {
        if (!vr1_bloom_may_contain(v)) return false;
        if (v <= v_max && v_map.find(static_cast<i64>(v)) != nullptr) return true;
        if (v <= r1_max && r1_map.find(static_cast<i64>(v)) != nullptr) return true;
        return false;
    }

    // Partition live registers at end of P_base into V_snap (<= min(45, R-3)) + 3 scratch regs (s0, s1, s2).
    bool init_from_state(int num_regs, i64 value_limit,
                         const i64 regs_in[64], const uint8_t def_in[64],
                         size_t r3_cap, i64 max_target_hint,
                         R3Workspace& workspace,
                         bool prefer_explicit_vsnap = false,
                         const std::vector<uint8_t>* explicit_vregs = nullptr,
                         const uint8_t explicit_scratch[3] = nullptr) {
        R = num_regs;
        vl = value_limit;
        ws = &workspace;
        if (R < 4 || R > 64) return false;

        std::memcpy(base_regs, regs_in, sizeof(base_regs));
        std::memcpy(base_def, def_in, sizeof(base_def));

        pvals.clear();
        pregs.clear();

        if (prefer_explicit_vsnap && explicit_vregs != nullptr && explicit_scratch != nullptr) {
            s0 = explicit_scratch[0];
            s1 = explicit_scratch[1];
            s2 = explicit_scratch[2];
            scratch_mask = (1ULL << s0) | (1ULL << s1) | (1ULL << s2);
            std::unordered_set<i64> seen_v;
            for (uint8_t r : *explicit_vregs) {
                if (r >= R || !base_def[r]) continue;
                if ((scratch_mask >> r) & 1ULL) continue;
                i64 v = base_regs[r];
                if (v < 1 || v > vl) continue;
                if (seen_v.insert(v).second) {
                    pvals.push_back(v);
                    pregs.push_back(r);
                    if (pvals.size() >= 45) break;
                }
            }
        } else {
            // Collect distinct defined registers and pick 3 scratch registers maximizing V_snap diversity.
            std::vector<uint8_t> undef_regs;
            std::vector<uint8_t> dup_regs;
            std::vector<std::pair<i64, uint8_t>> uniq_regs;
            std::unordered_map<i64, uint8_t> seen_val;
            for (int r = 0; r < R; ++r) {
                if (!base_def[r]) {
                    undef_regs.push_back(static_cast<uint8_t>(r));
                } else {
                    i64 v = base_regs[r];
                    if (v < 1 || v > vl) {
                        dup_regs.push_back(static_cast<uint8_t>(r));
                    } else if (seen_val.find(v) != seen_val.end()) {
                        dup_regs.push_back(static_cast<uint8_t>(r));
                    } else {
                        seen_val.emplace(v, static_cast<uint8_t>(r));
                        uniq_regs.push_back({v, static_cast<uint8_t>(r)});
                    }
                }
            }

            std::vector<uint8_t> scratch;
            for (uint8_t r : undef_regs) {
                if (scratch.size() < 3) scratch.push_back(r);
            }
            for (uint8_t r : dup_regs) {
                if (scratch.size() < 3) scratch.push_back(r);
            }

            // If we still need scratch registers, sacrifice least diverse uniq_regs
            int band_cnt[65];
            std::memset(band_cnt, 0, sizeof(band_cnt));
            for (const auto& pr : uniq_regs) {
                ++band_cnt[std::min(64, bitlen_i64(pr.first))];
            }

            std::vector<uint8_t> chosen_uniq_removed(uniq_regs.size(), 0);
            while (scratch.size() < 3 && uniq_regs.size() > 1) {
                size_t worst_idx = uniq_regs.size();
                int64_t worst_score = std::numeric_limits<int64_t>::max();
                for (size_t i = 0; i < uniq_regs.size(); ++i) {
                    if (chosen_uniq_removed[i]) continue;
                    i64 v = uniq_regs[i].first;
                    int bl = std::min(64, bitlen_i64(v));
                    int64_t keep_sc = 0;
                    if (v == 1) keep_sc += 1000000;
                    else if (v == 2) keep_sc += 500000;
                    else if (v <= 64) keep_sc += 150000;
                    if ((v & 1LL) == 1LL) keep_sc += 2000;
                    if (band_cnt[bl] <= 1) keep_sc += 40000;
                    else keep_sc -= static_cast<int64_t>(band_cnt[bl]) * 8000;
                    if (v > max_target_hint && max_target_hint > 0) keep_sc -= 5000;
                    if (keep_sc < worst_score) {
                        worst_score = keep_sc;
                        worst_idx = i;
                    }
                }
                if (worst_idx >= uniq_regs.size()) break;
                chosen_uniq_removed[worst_idx] = 1;
                --band_cnt[std::min(64, bitlen_i64(uniq_regs[worst_idx].first))];
                scratch.push_back(uniq_regs[worst_idx].second);
            }
            if (scratch.size() < 3) return false;

            s0 = scratch[0];
            s1 = scratch[1];
            s2 = scratch[2];
            scratch_mask = (1ULL << s0) | (1ULL << s1) | (1ULL << s2);

            // Keep up to 45 most diverse remaining distinct values
            std::vector<std::pair<i64, uint8_t>> kept;
            kept.reserve(uniq_regs.size());
            for (size_t i = 0; i < uniq_regs.size(); ++i) {
                if (!chosen_uniq_removed[i]) kept.push_back(uniq_regs[i]);
            }
            std::sort(kept.begin(), kept.end());
            const size_t cap_v = std::min<size_t>(45, static_cast<size_t>(R - 3));
            if (kept.size() > cap_v) {
                // Stratified pick across sorted order keeping smallest & largest
                std::vector<std::pair<i64, uint8_t>> sel;
                sel.reserve(cap_v);
                for (size_t k = 0; k < cap_v; ++k) {
                    size_t idx = (k * (kept.size() - 1)) / std::max<size_t>(1, cap_v - 1);
                    sel.push_back(kept[idx]);
                }
                kept = std::move(sel);
            }
            for (const auto& pr : kept) {
                pvals.push_back(pr.first);
                pregs.push_back(pr.second);
            }
        }

        if (pvals.empty()) return false;
        build_tables(r3_cap, max_target_hint);
        return true;
    }

    void build_tables(size_t r3_cap, i64 max_target_hint) {
        const size_t K = pvals.size();
        // Sort V_snap ascending by value for cache-friendly ordered scans
        std::vector<size_t> ord(K);
        for (size_t i = 0; i < K; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return pvals[a] < pvals[b]; });
        std::vector<i64> spv(K);
        std::vector<uint8_t> spr(K);
        for (size_t i = 0; i < K; ++i) {
            spv[i] = pvals[ord[i]];
            spr[i] = pregs[ord[i]];
        }
        pvals.swap(spv);
        pregs.swap(spr);

        pfast.resize(K);
        v_map.init(K * 2 + 16);
        std::memset(vr1_bloom.data(), 0, sizeof(vr1_bloom));
        v_max = 0;
        vr1_max = 0;
        all_ge2_slots.clear();
        small_d_slots.clear();
        large_c_slots.clear();
        mult_c_slots.clear();

        for (size_t i = 0; i < K; ++i) {
            i64 v = pvals[i];
            pfast[i].init(v);
            v_map.insert_if_absent(v, pregs[i]);
            vr1_bloom_add(static_cast<u64>(v));
            if (static_cast<u64>(v) > v_max) v_max = static_cast<u64>(v);
            if (v >= 2) all_ge2_slots.push_back(static_cast<uint8_t>(i));
            if (v >= 2 && v <= 64 && small_d_slots.size() < 12) {
                small_d_slots.push_back(static_cast<uint8_t>(i));
            }
        }

        // Up to 12 largest values in V_snap for large-shift 8-op scan
        for (size_t ri = K; ri > 0 && large_c_slots.size() < 12; --ri) {
            large_c_slots.push_back(static_cast<uint8_t>(ri - 1));
        }

        // Up to 32 best multipliers c >= 2 spanning scales evenly
        if (all_ge2_slots.size() <= 32) {
            mult_c_slots = all_ge2_slots;
        } else {
            mult_c_slots.reserve(32);
            std::vector<uint8_t> used(K, 0);
            // Always take smallest 8 multipliers (highest hit rate for X +- c*Y)
            for (size_t i = 0; i < 8 && i < all_ge2_slots.size(); ++i) {
                mult_c_slots.push_back(all_ge2_slots[i]);
                used[all_ge2_slots[i]] = 1;
            }
            // Stratify remaining 24 across all_ge2_slots
            const size_t rem_slots = all_ge2_slots.size() - 8;
            for (size_t k = 0; k < 24 && mult_c_slots.size() < 32; ++k) {
                size_t idx = 8 + (k * (rem_slots - 1)) / 23;
                uint8_t sl = all_ge2_slots[idx];
                if (!used[sl]) {
                    used[sl] = 1;
                    mult_c_slots.push_back(sl);
                }
            }
        }

        // 1. Build exact R1 = V_snap op V_snap (disjoint from V_snap)
        r1_vals.clear();
        r1_entries.clear();
        r1_fast.clear();
        r1_map.init(K * K * 2 + 64);
        r1_max = 0;

        const i128 vl128 = static_cast<i128>(vl);
        auto try_ins_r1 = [&](i64 val, uint8_t op, uint8_t ra, uint8_t rb) {
            if (val < 1 || val > vl) return;
            if (v_map.find(val) != nullptr) return;
            if (r1_vals.size() >= 65500) return;
            uint16_t idx = static_cast<uint16_t>(r1_vals.size());
            if (r1_map.insert_if_absent(val, idx)) {
                r1_vals.push_back(val);
                r1_entries.push_back({op, ra, rb});
                FastDiv fd;
                fd.init(val);
                r1_fast.push_back(fd);
                vr1_bloom_add(static_cast<u64>(val));
                if (static_cast<u64>(val) > r1_max) r1_max = static_cast<u64>(val);
            }
        };

        // Ensure 1 = r / r is always in V U R1
        if (v_map.find(1LL) == nullptr && K > 0) {
            try_ins_r1(1LL, OP_DIV, pregs[0], pregs[0]);
        }
        for (size_t i = 0; i < K; ++i) {
            const i64 a = pvals[i];
            const uint8_t ra = pregs[i];
            for (size_t j = i; j < K; ++j) {
                const i64 b = pvals[j];
                const uint8_t rb = pregs[j];
                i128 s = static_cast<i128>(a) + b;
                if (s <= vl128) try_ins_r1(static_cast<i64>(s), OP_ADD, ra, rb);
                i128 pr = static_cast<i128>(a) * b;
                if (pr <= vl128) try_ins_r1(static_cast<i64>(pr), OP_MUL, ra, rb);
                if (b > a) {
                    try_ins_r1(b - a, OP_SUB, rb, ra);
                    if (a >= 2 && (b % a) == 0) try_ins_r1(b / a, OP_DIV, rb, ra);
                }
            }
        }

        // 2. Build epoch-stamped R2 = R1 op V_snap (+ R1 self-ops), bit-band round-robin
        const size_t nr1 = r1_vals.size();
        const size_t r2_cap = std::min<size_t>(R2Table::MAX_ENTRIES, std::max<size_t>(1024, r3_cap / 2));
        ws->r2.clear(r2_cap);

        std::vector<uint16_t> r1_rr;
        r1_rr.reserve(nr1);
        {
            std::array<std::vector<uint16_t>, 65> r1_by_bl;
            int min_bl = 64, max_bl = 0;
            for (size_t i = 0; i < nr1; ++i) {
                int bl = std::max(1, std::min(63, bitlen_i64(r1_vals[i])));
                r1_by_bl[bl].push_back(static_cast<uint16_t>(i));
                if (bl < min_bl) min_bl = bl;
                if (bl > max_bl) max_bl = bl;
            }
            std::array<size_t, 65> pos{};
            bool any = true;
            while (any) {
                any = false;
                for (int b = min_bl; b <= max_bl; ++b) {
                    if (pos[b] < r1_by_bl[b].size()) {
                        r1_rr.push_back(r1_by_bl[b][pos[b]++]);
                        any = true;
                    }
                }
            }
        }

        auto try_ins_r2 = [&](u64 val, uint32_t rec) {
            if (val < 1 || val > static_cast<u64>(vl)) return;
            if (in_v_or_r1(val)) return;
            ws->r2.insert_if_absent(val, rec);
        };

        // Pass 2a: R1 self-ops (2*v1, v1^2)
        for (uint16_t ri : r1_rr) {
            if (ws->r2.full) break;
            const i64 v1 = r1_vals[ri];
            const R1Entry& e = r1_entries[ri];
            i128 d2 = static_cast<i128>(v1) + v1;
            if (d2 <= vl128) {
                try_ins_r2(static_cast<u64>(d2),
                           pack_r2_recipe(e.ra, e.rb, R2_SELF_RC, e.op, R2_OP_ADD));
            }
            if (v1 >= 2) {
                i128 sq = static_cast<i128>(v1) * v1;
                if (sq <= vl128) {
                    try_ins_r2(static_cast<u64>(sq),
                               pack_r2_recipe(e.ra, e.rb, R2_SELF_RC, e.op, R2_OP_MUL));
                }
            }
        }
        // Pass 2b: R1 op V_snap
        for (uint16_t ri : r1_rr) {
            if (ws->r2.full) break;
            const i64 v1 = r1_vals[ri];
            const R1Entry& e = r1_entries[ri];
            for (size_t sl = 0; sl < K; ++sl) {
                if (ws->r2.full) break;
                const i64 c = pvals[sl];
                const uint8_t rc = pregs[sl];
                i128 s = static_cast<i128>(v1) + c;
                if (s <= vl128) {
                    try_ins_r2(static_cast<u64>(s), pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_ADD));
                }
                if (v1 > c) {
                    try_ins_r2(static_cast<u64>(v1 - c),
                               pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_SUB));
                } else if (c > v1) {
                    try_ins_r2(static_cast<u64>(c - v1),
                               pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_RSUB));
                }
                if (c >= 2) {
                    i128 pr = static_cast<i128>(v1) * c;
                    if (pr <= vl128) {
                        try_ins_r2(static_cast<u64>(pr),
                                   pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_MUL));
                    }
                    if (v1 >= c + c) {
                        i64 q, rem;
                        pfast[sl].divmod(v1, q, rem);
                        if (rem == 0 && q >= 2) {
                            try_ins_r2(static_cast<u64>(q),
                                       pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_DIV));
                        }
                    }
                }
                if (v1 >= 2 && c >= v1 + v1) {
                    i64 q, rem;
                    r1_fast[ri].divmod(c, q, rem);
                    if (rem == 0 && q >= 2) {
                        try_ins_r2(static_cast<u64>(q),
                                   pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_RDIV));
                    }
                }
            }
        }

        // Sort ws->r2.r2_vals for fast 6-op (R2 op R3) two-pointer scan
        std::sort(ws->r2.r2_vals.begin(), ws->r2.r2_vals.end());

        // 3. Build S (<= r3_cap u64 values ONLY!) strictly from V U R1 U R2 U (R1 op R1) U (R2 op V)
        std::vector<u64>& S = ws->S;
        S.clear();
        if (S.capacity() < r3_cap) S.reserve(r3_cap);

        // Always keep ALL V_snap, R1, R2 entries (never discarded!)
        for (i64 v : pvals) S.push_back(static_cast<u64>(v));
        for (i64 v : r1_vals) S.push_back(static_cast<u64>(v));
        for (u64 v : ws->r2.r2_vals) {
            if (S.size() < r3_cap) S.push_back(v);
        }

        if (S.size() < r3_cap) {
            const size_t rem_total = r3_cap - S.size();
            const u64 max_T = (max_target_hint > 0) ? static_cast<u64>(std::min(vl, max_target_hint))
                                                    : static_cast<u64>(vl);
            const u64 sq_T = exact_uisqrt(max_T);
            const u64 mid_lim = static_cast<u64>(
                std::min<u128>(static_cast<u128>(vl), std::max<u128>(1000000ULL, static_cast<u128>(sq_T) * 32ULL)));
            const int mid_bl = std::max(1, std::min(63, bitlen64(mid_lim)));
            const int maxT_bl = std::max(mid_bl, std::min(63, bitlen64(max_T)));
            const int vl_bl = std::max(maxT_bl, std::min(63, bitlen64(static_cast<u64>(vl))));

            auto build_bl_quotas = [&](size_t budget, std::array<size_t, 65>& q) {
                q.fill(0);
                if (budget == 0) return;
                // Concentrate density in the two high-yield MITM zones:
                //   1) Multiplicative / scaled zone: [1 .. mid_bl] (around isqrt(max_T) * 32)
                //   2) Additive / subtractive target zone: (mid_bl .. maxT_bl] (especially top 8 bits!)
                // Use generous 2.5x per-band caps so S actually fills up to r3_cap without starving!
                size_t b_low = budget * 45 / 100;
                size_t b_hi = (maxT_bl > mid_bl) ? (budget * 47 / 100) : 0;
                size_t b_top = (vl_bl > maxT_bl) ? (budget - b_low - b_hi) : 0;
                if (maxT_bl == mid_bl) b_low += (budget - b_low - b_top);
                if (vl_bl == maxT_bl) {
                    if (maxT_bl > mid_bl) b_hi += (budget - b_low - b_hi);
                    else b_low = budget;
                }

                // Low-mid zone: ramp weight toward [mid_bl - 10 .. mid_bl]
                size_t low_per = std::max<size_t>(256, (b_low * 5) / static_cast<size_t>(std::max(1, mid_bl) * 2));
                for (int b = 1; b <= mid_bl; ++b) {
                    if (b <= 14) q[b] = std::min<size_t>(low_per, static_cast<size_t>(1ULL << b) * 3);
                    else if (b >= mid_bl - 8) q[b] = low_per * 2;
                    else q[b] = low_per;
                }
                if (maxT_bl > mid_bl) {
                    size_t hi_per = std::max<size_t>(
                        256, (b_hi * 5) / static_cast<size_t>((maxT_bl - mid_bl) * 2));
                    for (int b = mid_bl + 1; b <= maxT_bl; ++b) {
                        // Top 6 bits near max_T get extra capacity for dense X + Y and X - Y hits!
                        q[b] = (b >= maxT_bl - 5) ? (hi_per * 3) : (hi_per * 3 / 2);
                    }
                }
                if (vl_bl > maxT_bl) {
                    size_t top_per = std::max<size_t>(
                        128, (b_top * 5) / static_cast<size_t>((vl_bl - maxT_bl) * 2));
                    for (int b = maxT_bl + 1; b <= vl_bl; ++b) q[b] = top_per * 2;
                }
            };

            // 3A. R1 op R1 (exact half budget; unused flows to R2 op V)
            const size_t cap_r1r1 = rem_total / 2;
            const size_t limit_after_r1r1 = S.size() + cap_r1r1;
            const size_t est_r1r1_raw = (nr1 * (nr1 + 1) / 2) * 3;
            const bool cap_r1r1_active = (est_r1r1_raw > cap_r1r1);

            std::array<size_t, 65> bl_q{}, bl_c{};
            if (cap_r1r1_active) build_bl_quotas(cap_r1r1, bl_q);

            auto push_r1r1 = [&](u64 val) {
                if (S.size() >= limit_after_r1r1) return;
                if (cap_r1r1_active) {
                    int bl = bitlen64(val);
                    if (bl_c[bl] >= bl_q[bl]) return;
                    ++bl_c[bl];
                }
                S.push_back(val);
            };

            if (nr1 > 0 && cap_r1r1 > 0) {
                // Iterate r1_rr (bit-band round-robin) so all scales are sampled evenly if capped!
                for (size_t ii = 0; ii < nr1 && S.size() < limit_after_r1r1; ++ii) {
                    const u64 a = static_cast<u64>(r1_vals[r1_rr[ii]]);
                    for (size_t jj = ii; jj < nr1 && S.size() < limit_after_r1r1; ++jj) {
                        const u64 b = static_cast<u64>(r1_vals[r1_rr[jj]]);
                        u128 s = static_cast<u128>(a) + b;
                        if (s <= static_cast<u128>(vl)) push_r1r1(static_cast<u64>(s));
                        if (a > b) push_r1r1(a - b);
                        else if (b > a) push_r1r1(b - a);
                        u128 pr = static_cast<u128>(a) * b;
                        if (pr <= static_cast<u128>(vl)) push_r1r1(static_cast<u64>(pr));
                    }
                }
            }

            // 3B. R2 op V_snap (+ R2 self-ops) gets all remaining budget up to r3_cap
            const size_t cap_r2v = (S.size() < r3_cap) ? (r3_cap - S.size()) : 0;
            const size_t nr2 = ws->r2.r2_vals.size();
            if (nr2 > 0 && cap_r2v > 0) {
                const size_t est_r2v_raw = nr2 * (K * 3 + 2);
                const bool cap_r2v_active = (est_r2v_raw > cap_r2v);
                std::array<size_t, 65> bl_q2{}, bl_c2{};
                if (cap_r2v_active) build_bl_quotas(cap_r2v, bl_q2);

                auto push_r2v = [&](u64 val) {
                    if (S.size() >= r3_cap) return;
                    if (cap_r2v_active) {
                        int bl = bitlen64(val);
                        if (bl_c2[bl] >= bl_q2[bl]) return;
                        ++bl_c2[bl];
                    }
                    S.push_back(val);
                };

                // Build bit-band round-robin order for R2 so every bit scale is visited evenly
                std::array<std::vector<uint32_t>, 65> r2_by_bl;
                int r2_min_bl = 64, r2_max_bl = 0;
                for (size_t i = 0; i < nr2; ++i) {
                    int bl = std::max(1, std::min(63, bitlen64(ws->r2.r2_vals[i])));
                    r2_by_bl[bl].push_back(static_cast<uint32_t>(i));
                    if (bl < r2_min_bl) r2_min_bl = bl;
                    if (bl > r2_max_bl) r2_max_bl = bl;
                }

                // R2 self-ops (2*v2, v2^2) first (fast, huge upper-bit reach)
                const size_t self_lim = std::min(r3_cap, S.size() + cap_r2v / 8 + 1024);
                {
                    std::array<size_t, 65> pos{};
                    bool any = true;
                    while (any && S.size() < self_lim) {
                        any = false;
                        for (int b = r2_min_bl; b <= r2_max_bl && S.size() < self_lim; ++b) {
                            if (pos[b] < r2_by_bl[b].size()) {
                                u64 v2 = ws->r2.r2_vals[r2_by_bl[b][pos[b]++]];
                                u128 d2 = static_cast<u128>(v2) + v2;
                                if (d2 <= static_cast<u128>(vl)) push_r2v(static_cast<u64>(d2));
                                u128 sq = static_cast<u128>(v2) * v2;
                                if (sq <= static_cast<u128>(vl)) push_r2v(static_cast<u64>(sq));
                                any = true;
                            }
                        }
                    }
                }

                // R2 op V_snap in bit-band round-robin order (bounded scan iterations for speed)
                std::array<size_t, 65> pos{};
                const size_t max_r2_visits = std::min(nr2, std::max<size_t>(4096, (cap_r2v * 2) / std::max<size_t>(1, K)));
                size_t visited = 0;
                bool any = true;
                while (any && S.size() < r3_cap && visited < max_r2_visits) {
                    any = false;
                    for (int b = r2_min_bl; b <= r2_max_bl && S.size() < r3_cap && visited < max_r2_visits; ++b) {
                        if (pos[b] < r2_by_bl[b].size()) {
                            const u64 v2 = ws->r2.r2_vals[r2_by_bl[b][pos[b]++]];
                            ++visited;
                            any = true;
                            for (size_t sl = 0; sl < K && S.size() < r3_cap; ++sl) {
                                const u64 c = static_cast<u64>(pvals[sl]);
                                u128 s = static_cast<u128>(v2) + c;
                                if (s <= static_cast<u128>(vl)) push_r2v(static_cast<u64>(s));
                                if (v2 > c) push_r2v(v2 - c);
                                else if (c > v2) push_r2v(c - v2);
                                if (c >= 2) {
                                    u128 pr = static_cast<u128>(v2) * c;
                                    if (pr <= static_cast<u128>(vl)) push_r2v(static_cast<u64>(pr));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Fast 4-pass 16-bit LSB Radix Sort + in-place deduplication
        radix_sort_dedup_u64(S, ws->radix_tmp);
    }

    // ---------- Exact Reconstruction Helpers (Zero Writes Outside {dst, tmp}) ----------

    static inline void emit_r2_recipe(uint32_t rec, uint8_t dst, std::vector<Instr>& ops) {
        const uint8_t ra = static_cast<uint8_t>(rec & 63U);
        const uint8_t rb = static_cast<uint8_t>((rec >> 6) & 63U);
        const uint8_t rc = static_cast<uint8_t>((rec >> 12) & 63U);
        const uint8_t op1 = static_cast<uint8_t>((rec >> 18) & 3U);
        const uint8_t op2 = static_cast<uint8_t>((rec >> 20) & 7U);
        ops.push_back({op1, ra, rb, dst});
        if (rc == R2_SELF_RC) {
            ops.push_back({(op2 == R2_OP_ADD) ? OP_ADD : OP_MUL, dst, dst, dst});
        } else if (op2 == R2_OP_ADD) {
            ops.push_back({OP_ADD, dst, rc, dst});
        } else if (op2 == R2_OP_SUB) {
            ops.push_back({OP_SUB, dst, rc, dst});
        } else if (op2 == R2_OP_RSUB) {
            ops.push_back({OP_SUB, rc, dst, dst});
        } else if (op2 == R2_OP_MUL) {
            ops.push_back({OP_MUL, dst, rc, dst});
        } else if (op2 == R2_OP_DIV) {
            ops.push_back({OP_DIV, dst, rc, dst});
        } else {
            ops.push_back({OP_DIV, rc, dst, dst});
        }
    }

    // Reconstruct any val in R_{\le 3} using ONLY registers {dst, tmp} (NEVER touching V_snap or 3rd scratch).
    // Returns register holding val (either a V_snap reg for 0-op, or dst), or INVALID_REG if not in R_{\le 3}.
    uint8_t reconstruct_le_3(u64 val, uint8_t dst, uint8_t tmp, std::vector<Instr>& ops) const {
        if (val < 1 || val > static_cast<u64>(vl)) return INVALID_REG;
        const i64 iv = static_cast<i64>(val);

        // 0-op: val in V_snap
        if (val <= v_max) {
            if (const uint8_t* pr = v_map.find(iv)) return *pr;
        }
        // 1-op: val in R1
        if (val <= r1_max) {
            if (const uint16_t* pi = r1_map.find(iv)) {
                const R1Entry& e = r1_entries[*pi];
                ops.push_back({e.op, e.ra, e.rb, dst});
                return dst;
            }
        }
        // 2-op: val in R2
        uint32_t rec = 0;
        if (ws->r2.find(val, rec)) {
            emit_r2_recipe(rec, dst, ops);
            return dst;
        }

        const u128 vl128 = static_cast<u128>(vl);

        // 3-op (R2 self-ops): v2 + v2, v2 * v2
        if ((val & 1ULL) == 0ULL && ws->r2.find(val >> 1, rec)) {
            emit_r2_recipe(rec, dst, ops);
            ops.push_back({OP_ADD, dst, dst, dst});
            return dst;
        }
        if (val >= 4ULL) {
            u64 sr = exact_uisqrt(val);
            if (static_cast<u128>(sr) * sr == static_cast<u128>(val) && ws->r2.find(sr, rec)) {
                emit_r2_recipe(rec, dst, ops);
                ops.push_back({OP_MUL, dst, dst, dst});
                return dst;
            }
        }

        // 3-op (R2 op V_snap) - uses ONLY dst (never touches tmp!)
        const size_t K = pvals.size();
        for (size_t sl = 0; sl < K; ++sl) {
            const u64 c = static_cast<u64>(pvals[sl]);
            const uint8_t rc = pregs[sl];
            if (val > c && ws->r2.find(val - c, rec)) {
                emit_r2_recipe(rec, dst, ops);
                ops.push_back({OP_ADD, dst, rc, dst});
                return dst;
            }
            if (static_cast<u128>(val) + c <= vl128 && ws->r2.find(val + c, rec)) {
                emit_r2_recipe(rec, dst, ops);
                ops.push_back({OP_SUB, dst, rc, dst});
                return dst;
            }
            if (c > val && ws->r2.find(c - val, rec)) {
                emit_r2_recipe(rec, dst, ops);
                ops.push_back({OP_SUB, rc, dst, dst});
                return dst;
            }
            if (c >= 2) {
                i64 q, rem;
                pfast[sl].divmod(iv, q, rem);
                if (rem == 0 && q >= 1 && ws->r2.find(static_cast<u64>(q), rec)) {
                    emit_r2_recipe(rec, dst, ops);
                    ops.push_back({OP_MUL, dst, rc, dst});
                    return dst;
                }
                u128 vc = static_cast<u128>(val) * c;
                if (vc <= vl128 && ws->r2.find(static_cast<u64>(vc), rec)) {
                    emit_r2_recipe(rec, dst, ops);
                    ops.push_back({OP_DIV, dst, rc, dst});
                    return dst;
                }
            }
            if (val >= 2 && c > val && (c % val) == 0 && ws->r2.find(c / val, rec)) {
                emit_r2_recipe(rec, dst, ops);
                ops.push_back({OP_DIV, rc, dst, dst});
                return dst;
            }
        }

        // 3-op (R1 op R1) - uses dst and tmp
        if (tmp != INVALID_REG) {
            const size_t nr1 = r1_vals.size();
            for (size_t i = 0; i < nr1; ++i) {
                const u64 a = static_cast<u64>(r1_vals[i]);
                const R1Entry& ea = r1_entries[i];
                if (val > a) {
                    u64 need = val - a;
                    if (need <= r1_max) {
                        if (const uint16_t* pj = r1_map.find(static_cast<i64>(need))) {
                            ops.push_back({ea.op, ea.ra, ea.rb, dst});
                            if (*pj == i) {
                                ops.push_back({OP_ADD, dst, dst, dst});
                            } else {
                                const R1Entry& eb = r1_entries[*pj];
                                ops.push_back({eb.op, eb.ra, eb.rb, tmp});
                                ops.push_back({OP_ADD, dst, tmp, dst});
                            }
                            return dst;
                        }
                    }
                }
                if (static_cast<u128>(val) + a <= vl128) {
                    u64 need = val + a;
                    if (need <= r1_max) {
                        if (const uint16_t* pj = r1_map.find(static_cast<i64>(need))) {
                            const R1Entry& eb = r1_entries[*pj];
                            ops.push_back({eb.op, eb.ra, eb.rb, dst});
                            ops.push_back({ea.op, ea.ra, ea.rb, tmp});
                            ops.push_back({OP_SUB, dst, tmp, dst});
                            return dst;
                        }
                    }
                }
                if (a > val) {
                    u64 need = a - val;
                    if (need <= r1_max) {
                        if (const uint16_t* pj = r1_map.find(static_cast<i64>(need))) {
                            const R1Entry& eb = r1_entries[*pj];
                            ops.push_back({ea.op, ea.ra, ea.rb, dst});
                            ops.push_back({eb.op, eb.ra, eb.rb, tmp});
                            ops.push_back({OP_SUB, dst, tmp, dst});
                            return dst;
                        }
                    }
                }
                if (a >= 2 && (val % a) == 0) {
                    u64 need = val / a;
                    if (need <= r1_max) {
                        if (const uint16_t* pj = r1_map.find(static_cast<i64>(need))) {
                            ops.push_back({ea.op, ea.ra, ea.rb, dst});
                            if (*pj == i) {
                                ops.push_back({OP_MUL, dst, dst, dst});
                            } else {
                                const R1Entry& eb = r1_entries[*pj];
                                ops.push_back({eb.op, eb.ra, eb.rb, tmp});
                                ops.push_back({OP_MUL, dst, tmp, dst});
                            }
                            return dst;
                        }
                    }
                }
            }
        }

        return INVALID_REG;
    }

    inline bool in_S(u64 val) const {
        const auto& S = ws->S;
        return std::binary_search(S.begin(), S.end(), val);
    }

    // ---------- 2-Branch R3 Two-Pointer MITM Search (0..9 ops) ----------
    // Finds shortest exact sequence <= max_budget ops using ONLY {s0, s1, s2} as scratch.
    bool search_target_mitm(i64 T_i64, int max_budget, std::vector<Instr>& best_ops,
                            double deadline_sec = 1e18,
                            const std::chrono::steady_clock::time_point* t_start = nullptr) const {
        best_ops.clear();
        if (T_i64 < 1 || T_i64 > vl) return false;
        const u64 T = static_cast<u64>(T_i64);
        const u128 vl128 = static_cast<u128>(vl);
        int best_cost = max_budget + 1;

        auto time_up = [&]() -> bool {
            if (!t_start) return false;
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - *t_start).count();
            return el >= deadline_sec;
        };

        auto try_accept = [&](std::vector<Instr>& cand) -> bool {
            const int c = static_cast<int>(cand.size());
            if (c >= best_cost) return false;
            if (!verify_scratch_snippet(base_regs, base_def, R, vl, scratch_mask, cand, T_i64)) {
                return false;
            }
            best_cost = c;
            best_ops = std::move(cand);
            return true;
        };

        // 0-op: T in V_snap
        if (T <= v_max && v_map.find(T_i64) != nullptr) {
            return true;  // 0 ops
        }
        if (max_budget <= 0) return false;

        // 1..3 ops: reconstruct_le_3(T)
        {
            std::vector<Instr> seq;
            seq.reserve(4);
            if (reconstruct_le_3(T, s0, s1, seq) != INVALID_REG) {
                try_accept(seq);
                if (best_cost <= 3) return true;
            }
        }
        if (best_cost <= 3 || max_budget <= 3) return !best_ops.empty();

        // 4-op: R3 op V_snap (and R3 self-ops: T/2, isqrt(T)) via O(log |S|) lookup
        if (best_cost > 4 && max_budget >= 4) {
            auto try_r3_v = [&](u64 X, uint8_t op, uint8_t rc, bool rev, bool self_op) {
                if (best_cost <= 4) return;
                if (!in_S(X)) return;
                std::vector<Instr> seq;
                seq.reserve(5);
                uint8_t rx = reconstruct_le_3(X, s0, s1, seq);
                if (rx == INVALID_REG) return;
                if (self_op) seq.push_back({op, rx, rx, s0});
                else if (!rev) seq.push_back({op, rx, rc, s0});
                else seq.push_back({op, rc, rx, s0});
                try_accept(seq);
            };
            if ((T & 1ULL) == 0ULL) try_r3_v(T >> 1, OP_ADD, 0, false, true);
            if (best_cost > 4 && T >= 4ULL) {
                u64 sr = exact_uisqrt(T);
                if (static_cast<u128>(sr) * sr == static_cast<u128>(T))
                    try_r3_v(sr, OP_MUL, 0, false, true);
            }
            for (size_t sl = 0; sl < pvals.size() && best_cost > 4; ++sl) {
                const u64 c = static_cast<u64>(pvals[sl]);
                const uint8_t rc = pregs[sl];
                if (T > c) try_r3_v(T - c, OP_ADD, rc, false, false);
                if (best_cost > 4 && static_cast<u128>(T) + c <= vl128)
                    try_r3_v(T + c, OP_SUB, rc, false, false);
                if (best_cost > 4 && c > T) try_r3_v(c - T, OP_SUB, rc, true, false);
                if (best_cost > 4 && c >= 2) {
                    i64 q, rem;
                    pfast[sl].divmod(T_i64, q, rem);
                    if (rem == 0 && q >= 1) try_r3_v(static_cast<u64>(q), OP_MUL, rc, false, false);
                    u128 tc = static_cast<u128>(T) * c;
                    if (best_cost > 4 && tc <= vl128)
                        try_r3_v(static_cast<u64>(tc), OP_DIV, rc, false, false);
                }
                if (best_cost > 4 && T >= 2 && c > T && (c % T) == 0)
                    try_r3_v(c / T, OP_DIV, rc, true, false);
            }
            if (best_cost <= 4) return true;
        }
        if (max_budget <= 4) return !best_ops.empty();

        // 5-op: R3 op R1 via binary search on S
        if (best_cost > 5 && max_budget >= 5) {
            const size_t nr1 = r1_vals.size();
            auto try_r3_r1 = [&](u64 X, uint8_t op, size_t r1_idx, bool rev) {
                if (best_cost <= 5) return;
                if (!in_S(X)) return;
                std::vector<Instr> seq;
                seq.reserve(6);
                uint8_t rx = reconstruct_le_3(X, s0, s1, seq);
                if (rx == INVALID_REG) return;
                const R1Entry& e = r1_entries[r1_idx];
                seq.push_back({e.op, e.ra, e.rb, s1});
                if (!rev) seq.push_back({op, rx, s1, s0});
                else seq.push_back({op, s1, rx, s0});
                try_accept(seq);
            };
            for (size_t i = 0; i < nr1 && best_cost > 5; ++i) {
                const u64 v1 = static_cast<u64>(r1_vals[i]);
                if (T > v1) try_r3_r1(T - v1, OP_ADD, i, false);
                if (best_cost > 5 && static_cast<u128>(T) + v1 <= vl128)
                    try_r3_r1(T + v1, OP_SUB, i, false);
                if (best_cost > 5 && v1 > T) try_r3_r1(v1 - T, OP_SUB, i, true);
                if (best_cost > 5 && v1 >= 2) {
                    i64 q, rem;
                    r1_fast[i].divmod(T_i64, q, rem);
                    if (rem == 0 && q >= 1) try_r3_r1(static_cast<u64>(q), OP_MUL, i, false);
                    u128 tv1 = static_cast<u128>(T) * v1;
                    if (best_cost > 5 && tv1 <= vl128)
                        try_r3_r1(static_cast<u64>(tv1), OP_DIV, i, false);
                }
            }
            if (best_cost <= 5) return true;
        }
        if (max_budget <= 5) return !best_ops.empty();

        const auto& S = ws->S;
        const size_t N = S.size();
        if (N == 0) return !best_ops.empty();

        // Helper: emit (X op Y) with optional trailing +- d (where d in V_snap or R1)
        auto emit_r3_r3_opt_d = [&](u64 X, u64 Y, uint8_t op, bool rev_xy,
                                    u64 d_val, int d_sign) -> bool {
            // d_sign: 0 = exact, +1 = (X op Y) + d == T, -1 = (X op Y) - d == T
            const uint8_t* pv = nullptr;
            const uint16_t* pr1 = nullptr;
            int d_extra = 0;
            if (d_sign != 0) {
                if (d_val <= v_max) pv = v_map.find(static_cast<i64>(d_val));
                if (pv != nullptr) {
                    d_extra = 1;
                } else if (d_val <= r1_max) {
                    pr1 = r1_map.find(static_cast<i64>(d_val));
                    if (pr1 != nullptr) d_extra = 2;
                    else return false;
                } else {
                    return false;
                }
            }
            std::vector<Instr> seq;
            seq.reserve(10);
            uint8_t rx = reconstruct_le_3(X, s0, s1, seq);
            if (rx == INVALID_REG) return false;
            if (static_cast<int>(seq.size()) + 1 + d_extra >= best_cost) return false;

            uint8_t ry = INVALID_REG;
            if (X == Y && op != OP_SUB) {
                ry = rx;
            } else {
                ry = reconstruct_le_3(Y, s1, s2, seq);
                if (ry == INVALID_REG) return false;
            }
            if (!rev_xy) seq.push_back({op, rx, ry, s0});
            else seq.push_back({op, ry, rx, s0});

            if (d_sign != 0) {
                uint8_t dop = (d_sign > 0) ? OP_ADD : OP_SUB;
                if (pv != nullptr) {
                    seq.push_back({dop, s0, *pv, s0});
                } else {
                    const R1Entry& ed = r1_entries[*pr1];
                    seq.push_back({ed.op, ed.ra, ed.rb, s1});
                    seq.push_back({dop, s0, s1, s0});
                }
            }
            return try_accept(seq);
        };

        // Helper: emit (X op v2) with optional trailing +- d (where d in V_snap [7-op], R1 [8-op], or R2 [9-op]!)
        auto emit_r2_r3_opt_d = [&](u64 v2, u64 X, uint8_t op, bool rev_v2_x,
                                    u64 d_val, int d_sign) -> bool {
            const uint8_t* pv = nullptr;
            const uint16_t* pr1 = nullptr;
            uint32_t rec_d2 = 0;
            bool d_is_r2 = false;
            int d_extra = 0;
            if (d_sign != 0) {
                if (d_val <= v_max) pv = v_map.find(static_cast<i64>(d_val));
                if (pv != nullptr) {
                    d_extra = 1;
                } else if (d_val <= r1_max && (pr1 = r1_map.find(static_cast<i64>(d_val))) != nullptr) {
                    d_extra = 2;
                } else if (ws->r2.find(d_val, rec_d2)) {
                    d_is_r2 = true;
                    d_extra = 3;
                } else {
                    return false;
                }
            }
            if (5 + d_extra > max_budget && d_extra >= 2) {
                // Quick lower bound: could still be <= max_budget if X < 3 ops, so allow check!
            }
            uint32_t rec2 = 0;
            if (!ws->r2.find(v2, rec2)) return false;

            std::vector<Instr> seq;
            seq.reserve(10);
            uint8_t rx = reconstruct_le_3(X, s0, s1, seq);
            if (rx == INVALID_REG) return false;
            if (static_cast<int>(seq.size()) + 3 + d_extra >= best_cost) return false;
            emit_r2_recipe(rec2, s1, seq);  // uses ONLY s1 (never touches s0 or V_snap!)
            if (!rev_v2_x) seq.push_back({op, s1, rx, s0});
            else seq.push_back({op, rx, s1, s0});
            if (d_sign != 0) {
                uint8_t dop = (d_sign > 0) ? OP_ADD : OP_SUB;
                if (pv != nullptr) {
                    seq.push_back({dop, s0, *pv, s0});
                } else if (pr1 != nullptr) {
                    const R1Entry& ed = r1_entries[*pr1];
                    seq.push_back({ed.op, ed.ra, ed.rb, s1});
                    seq.push_back({dop, s0, s1, s0});
                } else if (d_is_r2) {
                    emit_r2_recipe(rec_d2, s1, seq);  // uses ONLY s1 (s0 untouched!)
                    seq.push_back({dop, s0, s1, s0});
                }
            }
            return try_accept(seq);
        };

        // ---------- 6-op (R2 op R3) + Simultaneous 7-op (+-V), 8-op (+-R1), 9-op (+-R2) Scan ----------
        if (best_cost > 6 && max_budget >= 6 && !ws->r2.r2_vals.empty() && !time_up()) {
            const auto& R2V = ws->r2.r2_vals;
            const size_t NR2 = R2V.size();
            const u64 r2_max_d = ws->r2.max_val;
            const u64 d_cap_r2r3 = (max_budget >= 9)
                                       ? std::max(vr1_max, r2_max_d)
                                       : ((max_budget >= 8) ? vr1_max : ((max_budget >= 7) ? v_max : 0ULL));

            auto check_r2r3_cross = [&](u64 v2, u64 X, uint8_t op, bool rev, u64 d, int d_sign) {
                if (d == 0 || d > d_cap_r2r3) return;
                if (best_cost > 7 && d <= v_max && vr1_bloom_may_contain(d)) {
                    if (emit_r2_r3_opt_d(v2, X, op, rev, d, d_sign)) return;
                }
                if (best_cost > 8 && max_budget >= 8 && d <= vr1_max && vr1_bloom_may_contain(d)) {
                    if (emit_r2_r3_opt_d(v2, X, op, rev, d, d_sign)) return;
                }
                if (best_cost > 9 && max_budget >= 9 && d <= r2_max_d) {
                    uint32_t dummy_rec;
                    if (ws->r2.find(d, dummy_rec)) {
                        emit_r2_r3_opt_d(v2, X, op, rev, d, d_sign);
                    }
                }
            };

            const u64 vl_u_loc = static_cast<u64>(vl);
            const u64* Sd_loc = S.data();

            // 6A. v2 + X ≈ T
            {
                size_t j = N - 1;
                for (size_t i = 0; i < NR2 && best_cost > 6; ++i) {
                    const u64 a = R2V[i];
                    if (static_cast<u128>(a) > static_cast<u128>(T) + d_cap_r2r3) break;
                    while (j > 0 && a + Sd_loc[j] > T) --j;
                    const u64 s = a + Sd_loc[j];
                    if (s == T) {
                        emit_r2_r3_opt_d(a, Sd_loc[j], OP_ADD, false, 0, 0);
                    } else if (d_cap_r2r3 > 0) {
                        if (s < T) {
                            check_r2r3_cross(a, Sd_loc[j], OP_ADD, false, T - s, +1);
                        } else if (s <= vl_u_loc) {
                            check_r2r3_cross(a, Sd_loc[j], OP_ADD, false, s - T, -1);
                        }
                        if (j > 0 && best_cost > 7) {
                            const u64 sm = a + Sd_loc[j - 1];
                            if (sm < T) check_r2r3_cross(a, Sd_loc[j - 1], OP_ADD, false, T - sm, +1);
                        }
                        if (j + 1 < N && best_cost > 7) {
                            const u64 s2 = a + Sd_loc[j + 1];
                            if (s2 <= vl_u_loc && s2 > T) {
                                check_r2r3_cross(a, Sd_loc[j + 1], OP_ADD, false, s2 - T, -1);
                            }
                        }
                        if (j + 2 < N && best_cost > 7) {
                            const u64 s3 = a + Sd_loc[j + 2];
                            if (s3 <= vl_u_loc && s3 > T) {
                                check_r2r3_cross(a, Sd_loc[j + 2], OP_ADD, false, s3 - T, -1);
                            }
                        }
                    }
                }
            }
            // 6B. X - v2 ≈ T (X ≈ T + v2)
            if (best_cost > 6) {
                const u64 sx = (T > d_cap_r2r3) ? (T - d_cap_r2r3) : 0ULL;
                size_t j = static_cast<size_t>(std::lower_bound(S.begin(), S.end(), sx) - S.begin());
                for (size_t i = 0; i < NR2 && best_cost > 6; ++i) {
                    const u64 a = R2V[i];
                    const u64 want = T + a;
                    if (static_cast<u128>(want) > vl128 + d_cap_r2r3) break;
                    while (j < N && Sd_loc[j] < want) ++j;
                    if (j < N) {
                        if (Sd_loc[j] == want) {
                            emit_r2_r3_opt_d(a, Sd_loc[j], OP_SUB, true, 0, 0);
                        } else if (d_cap_r2r3 > 0) {
                            check_r2r3_cross(a, Sd_loc[j], OP_SUB, true, Sd_loc[j] - want, -1);
                        }
                    }
                    if (j > 0 && d_cap_r2r3 > 0 && best_cost > 7 && Sd_loc[j - 1] > a) {
                        check_r2r3_cross(a, Sd_loc[j - 1], OP_SUB, true, want - Sd_loc[j - 1], +1);
                    }
                }
            }
            // 6C. v2 - X ≈ T (v2 ≈ T + X)
            if (best_cost > 6 && static_cast<u128>(R2V.back()) + d_cap_r2r3 >= static_cast<u128>(T)) {
                const u64 sr2 = (T > d_cap_r2r3) ? (T - d_cap_r2r3) : 0ULL;
                size_t i = static_cast<size_t>(std::lower_bound(R2V.begin(), R2V.end(), sr2) - R2V.begin());
                for (size_t j = 0; j < N && best_cost > 6; ++j) {
                    const u64 x = Sd_loc[j];
                    const u64 want = T + x;
                    if (static_cast<u128>(want) > static_cast<u128>(R2V.back()) + d_cap_r2r3) break;
                    while (i < NR2 && R2V[i] < want) ++i;
                    if (i < NR2) {
                        if (R2V[i] == want) {
                            emit_r2_r3_opt_d(R2V[i], x, OP_SUB, false, 0, 0);
                        } else if (d_cap_r2r3 > 0) {
                            check_r2r3_cross(R2V[i], x, OP_SUB, false, R2V[i] - want, -1);
                        }
                    }
                    if (i > 0 && d_cap_r2r3 > 0 && best_cost > 7 && R2V[i - 1] > x) {
                        check_r2r3_cross(R2V[i - 1], x, OP_SUB, false, want - R2V[i - 1], +1);
                    }
                }
            }
            // 6D. v2 * X ≈ T
            if (best_cost > 6) {
                size_t j = N - 1;
                for (size_t i = 0; i < NR2 && best_cost > 6; ++i) {
                    const u64 a = R2V[i];
                    if (a < 2) continue;
                    if (static_cast<u128>(a) * Sd_loc[0] > static_cast<u128>(T) + d_cap_r2r3) break;
                    while (j > 0 && static_cast<u128>(a) * Sd_loc[j] > static_cast<u128>(T)) --j;
                    const u128 pr = static_cast<u128>(a) * Sd_loc[j];
                    if (pr == static_cast<u128>(T)) {
                        emit_r2_r3_opt_d(a, Sd_loc[j], OP_MUL, false, 0, 0);
                    } else if (d_cap_r2r3 > 0) {
                        if (pr < static_cast<u128>(T)) {
                            u128 diff = static_cast<u128>(T) - pr;
                            if (diff <= d_cap_r2r3)
                                check_r2r3_cross(a, Sd_loc[j], OP_MUL, false, static_cast<u64>(diff), +1);
                        } else if (pr <= vl128) {
                            u128 diff = pr - static_cast<u128>(T);
                            if (diff <= d_cap_r2r3)
                                check_r2r3_cross(a, Sd_loc[j], OP_MUL, false, static_cast<u64>(diff), -1);
                        }
                        if (j + 1 < N && best_cost > 7) {
                            const u128 pr2 = static_cast<u128>(a) * Sd_loc[j + 1];
                            if (pr2 <= vl128 && pr2 > static_cast<u128>(T)) {
                                u128 diff = pr2 - static_cast<u128>(T);
                                if (diff <= d_cap_r2r3)
                                    check_r2r3_cross(a, Sd_loc[j + 1], OP_MUL, false,
                                                     static_cast<u64>(diff), -1);
                            }
                        }
                    }
                }
            }

            // 6E. Ultra-fast (R2 * R2) +- {V, R1, R2} (6/7/8 ops, ~1 ms! L2-resident Bloom only!)
            if (best_cost > 6 && max_budget >= 6 && !time_up()) {
                size_t j = NR2 - 1;
                const u64 sq_t_r2 = exact_uisqrt(static_cast<u64>(
                    std::min<u128>(vl128, static_cast<u128>(T) + std::max(vr1_max, r2_max_d)))) + 1;
                auto try_r2r2_d = [&](u64 a, u64 b, u64 d, int d_sign) {
                    if (d == 0) return;
                    bool ok_d = false;
                    if (best_cost > 6 && d <= v_max && vr1_bloom_may_contain(d)) ok_d = true;
                    else if (best_cost > 7 && max_budget >= 7 && d <= r1_max && vr1_bloom_may_contain(d)) ok_d = true;
                    else if (best_cost > 8 && max_budget >= 8 && d <= r2_max_d) {
                        uint32_t dr;
                        if (ws->r2.find(d, dr)) ok_d = true;
                    }
                    if (!ok_d) return;
                    uint32_t ra2 = 0, rb2 = 0;
                    if (!ws->r2.find(a, ra2) || !ws->r2.find(b, rb2)) return;
                    std::vector<Instr> seq;
                    seq.reserve(10);
                    emit_r2_recipe(ra2, s0, seq);
                    if (a == b) {
                        seq.push_back({OP_MUL, s0, s0, s0});
                    } else {
                        emit_r2_recipe(rb2, s1, seq);
                        seq.push_back({OP_MUL, s0, s1, s0});
                    }
                    uint8_t rd = reconstruct_le_3(d, s1, s2, seq);
                    if (rd == INVALID_REG) return;
                    seq.push_back({(d_sign > 0) ? OP_ADD : OP_SUB, s0, rd, s0});
                    try_accept(seq);
                };
                for (size_t i = 0; i < NR2 && best_cost > 6; ++i) {
                    const u64 a = R2V[i];
                    if (a < 2) continue;
                    if (a > sq_t_r2) break;
                    if (j < i) j = i;
                    while (j > i && static_cast<u128>(a) * R2V[j] > static_cast<u128>(T)) --j;
                    const u128 pr = static_cast<u128>(a) * R2V[j];
                    if (pr < static_cast<u128>(T)) {
                        try_r2r2_d(a, R2V[j], static_cast<u64>(static_cast<u128>(T) - pr), +1);
                    } else if (pr > static_cast<u128>(T) && pr <= vl128) {
                        try_r2r2_d(a, R2V[j], static_cast<u64>(pr - static_cast<u128>(T)), -1);
                    }
                    if (j + 1 < NR2) {
                        const u128 pr2 = static_cast<u128>(a) * R2V[j + 1];
                        if (pr2 <= vl128 && pr2 > static_cast<u128>(T)) {
                            try_r2r2_d(a, R2V[j + 1], static_cast<u64>(pr2 - static_cast<u128>(T)), -1);
                        }
                    }
                }
            }

            // 6F. Ultra-fast (R1 * R3) +- {V, R1, R2, R3} (6/7/8/9 ops, ~0.5 ms!)
            if (best_cost > 6 && max_budget >= 6 && !time_up()) {
                const size_t nr1 = r1_vals.size();
                auto try_r1r3_d = [&](size_t r1_idx, u64 X, u64 d, int d_sign) {
                    if (d == 0) return;
                    bool ok_d = false;
                    if (best_cost > 6 && d <= v_max && vr1_bloom_may_contain(d)) ok_d = true;
                    else if (best_cost > 7 && max_budget >= 7 && d <= r1_max && vr1_bloom_may_contain(d)) ok_d = true;
                    else if (best_cost > 8 && max_budget >= 8 && d <= r2_max_d) {
                        uint32_t dr;
                        if (ws->r2.find(d, dr)) ok_d = true;
                    } else if (best_cost > 9 && max_budget >= 9 && in_S(d)) {
                        ok_d = true;
                    }
                    if (!ok_d) return;
                    std::vector<Instr> seq;
                    seq.reserve(10);
                    uint8_t rx = reconstruct_le_3(X, s0, s1, seq);
                    if (rx == INVALID_REG) return;
                    const R1Entry& e1 = r1_entries[r1_idx];
                    seq.push_back({e1.op, e1.ra, e1.rb, s1});
                    seq.push_back({OP_MUL, rx, s1, s0});
                    uint8_t rd = reconstruct_le_3(d, s1, s2, seq);
                    if (rd == INVALID_REG) return;
                    seq.push_back({(d_sign > 0) ? OP_ADD : OP_SUB, s0, rd, s0});
                    try_accept(seq);
                };
                for (size_t i = 0; i < nr1 && best_cost > 6; ++i) {
                    const u64 m = static_cast<u64>(r1_vals[i]);
                    if (m < 2 || m > T) continue;
                    const u64 q = T / m;
                    size_t pos = static_cast<size_t>(std::lower_bound(S.begin(), S.end(), q) - S.begin());
                    size_t lo = (pos >= 2) ? (pos - 2) : 0;
                    size_t hi = std::min(N, pos + 2);
                    for (size_t k = lo; k < hi && best_cost > 6; ++k) {
                        const u128 pr = static_cast<u128>(m) * Sd_loc[k];
                        if (pr > vl128) break;
                        if (pr < static_cast<u128>(T)) {
                            try_r1r3_d(i, Sd_loc[k], static_cast<u64>(static_cast<u128>(T) - pr), +1);
                        } else if (pr > static_cast<u128>(T)) {
                            try_r1r3_d(i, Sd_loc[k], static_cast<u64>(pr - static_cast<u128>(T)), -1);
                        }
                    }
                }
            }

            if (best_cost <= 6) return true;
        }
        if (max_budget <= 6 || best_cost <= 7) return !best_ops.empty();

        // ---------- 7-op (R3 op R3) + Simultaneous 8-op (+- V_snap) & 9-op (+- R1) Window Scans ----------
        const u64* Sd = S.data();
        const u64 vl_u = static_cast<u64>(vl);
        const u64 cross_lim = (max_budget >= 9) ? vr1_max : ((max_budget >= 8) ? v_max : 0ULL);

        auto check_crossing = [&](u64 X, u64 Y, uint8_t op, u64 d, int d_sign) {
            if (d == 0 || d > cross_lim) return;
            if (!vr1_bloom_may_contain(d)) return;
            if (best_cost <= 8 && d > v_max) return;
            emit_r3_r3_opt_d(X, Y, op, false, d, d_sign);
        };

        // 7A. Additive X + Y ≈ T (i up, j down; pure 64-bit since S[k] <= vl <= INT64_MAX < 2^63)
        if (best_cost > 7 && !time_up()) {
            const u64 T_plus_cross =
                (static_cast<u128>(T) + cross_lim > vl128) ? vl_u : (T + cross_lim);
            size_t j = static_cast<size_t>(
                std::upper_bound(S.begin(), S.end(), T_plus_cross) - S.begin());
            if (j > 0) --j;
            const u64 half_lim = (T_plus_cross >> 1) + 1ULL;
            for (size_t i = 0; i < N && best_cost > 7; ++i) {
                const u64 X = Sd[i];
                if (X > half_lim) break;
                if (j < i) j = i;
                while (j > i && X + Sd[j] > T) --j;
                const u64 s = X + Sd[j];
                if (s == T) {
                    emit_r3_r3_opt_d(X, Sd[j], OP_ADD, false, 0, 0);
                    if (best_cost <= 7) break;
                } else if (cross_lim > 0) {
                    if (s < T) {
                        const u64 diff = T - s;
                        if (diff <= cross_lim) check_crossing(X, Sd[j], OP_ADD, diff, +1);
                    } else if (s <= vl_u) {
                        const u64 diff = s - T;
                        if (diff <= cross_lim) check_crossing(X, Sd[j], OP_ADD, diff, -1);
                    }
                    if (j + 1 < N && best_cost > 7) {
                        const u64 s2 = X + Sd[j + 1];
                        if (s2 <= vl_u && s2 > T) {
                            const u64 diff = s2 - T;
                            if (diff <= cross_lim) check_crossing(X, Sd[j + 1], OP_ADD, diff, -1);
                        }
                    }
                }
            }
        }
        if (best_cost <= 7) return true;

        // 7B. Subtractive X - Y ≈ T (i up, j up; pure 64-bit)
        if (best_cost > 7 && !time_up()) {
            const u64 start_x = (T > cross_lim) ? (T - cross_lim) : 0ULL;
            size_t i = static_cast<size_t>(std::lower_bound(S.begin(), S.end(), start_x) - S.begin());
            const u128 max_want = vl128 + cross_lim;
            for (size_t j = 0; j < N && best_cost > 7; ++j) {
                const u64 Y = Sd[j];
                const u64 want = T + Y;  // T, Y <= INT64_MAX -> no u64 overflow!
                if (static_cast<u128>(want) > max_want) break;
                while (i < N && Sd[i] < want) ++i;
                if (i < N) {
                    if (Sd[i] == want) {
                        emit_r3_r3_opt_d(Sd[i], Y, OP_SUB, false, 0, 0);
                        if (best_cost <= 7) break;
                    } else if (cross_lim > 0) {
                        const u64 diff = Sd[i] - want;
                        if (diff <= cross_lim) check_crossing(Sd[i], Y, OP_SUB, diff, -1);
                    }
                }
                if (i > 0 && cross_lim > 0 && best_cost > 7 && Sd[i - 1] > Y) {
                    const u64 diff = want - Sd[i - 1];
                    if (diff <= cross_lim) check_crossing(Sd[i - 1], Y, OP_SUB, diff, +1);
                }
            }
        }
        if (best_cost <= 7) return true;

        // 7C. Multiplicative X * Y ≈ T (i up, j down, skipping X*Y > vl via __int128)
        if (best_cost > 7 && !time_up()) {
            const u128 T_plus_cross = static_cast<u128>(T) + cross_lim;
            const u64 max_x_sq = exact_uisqrt(static_cast<u64>(std::min<u128>(vl128, T_plus_cross))) + 1;
            size_t j = N - 1;
            if (Sd[0] >= 2) {
                u64 y_hi = static_cast<u64>(std::min<u128>(vl128, T_plus_cross / Sd[0] + 1));
                j = static_cast<size_t>(std::upper_bound(S.begin(), S.end(), y_hi) - S.begin());
                if (j >= N) j = N - 1;
            }
            for (size_t i = 0; i < N && best_cost > 7; ++i) {
                const u64 X = Sd[i];
                if (X < 2) continue;
                if (X > max_x_sq && static_cast<u128>(X) * X > T_plus_cross) break;
                if (j < i) j = i;
                while (j > i && static_cast<u128>(X) * Sd[j] > static_cast<u128>(T)) --j;
                const u128 pr = static_cast<u128>(X) * Sd[j];
                if (pr == static_cast<u128>(T)) {
                    emit_r3_r3_opt_d(X, Sd[j], OP_MUL, false, 0, 0);
                    if (best_cost <= 7) break;
                } else if (cross_lim > 0) {
                    if (pr < static_cast<u128>(T)) {
                        u128 diff = static_cast<u128>(T) - pr;
                        if (diff <= cross_lim)
                            check_crossing(X, Sd[j], OP_MUL, static_cast<u64>(diff), +1);
                    } else if (pr <= vl128) {
                        u128 diff = pr - static_cast<u128>(T);
                        if (diff <= cross_lim)
                            check_crossing(X, Sd[j], OP_MUL, static_cast<u64>(diff), -1);
                    }
                    if (j + 1 < N && best_cost > 7) {
                        const u128 pr2 = static_cast<u128>(X) * Sd[j + 1];
                        if (pr2 <= vl128 && pr2 > static_cast<u128>(T)) {
                            u128 diff = pr2 - static_cast<u128>(T);
                            if (diff <= cross_lim)
                                check_crossing(X, Sd[j + 1], OP_MUL, static_cast<u64>(diff), -1);
                        }
                    }
                }
            }
        }
        if (best_cost <= 7) return true;

        // Helper: 7/8/9-op shift-reduced R2 op R3 scan on T_sub = |T - c| (when T_sub < T/2)!
        // Runs even when max_budget == 7 (beats excl=8 via 7-op (R2 op R3) +- c!) and unlocks
        // 8-op (+- V) and 9-op (+- R1) when max_budget >= 8/9!
        std::vector<std::pair<u64, uint8_t>> shift_cands;
        shift_cands.reserve(pvals.size());
        for (size_t sl = 0; sl < pvals.size(); ++sl) {
            u64 c = static_cast<u64>(pvals[sl]);
            u64 dist = (T > c) ? (T - c) : (c - T);
            if (dist > 0) shift_cands.push_back({dist, static_cast<uint8_t>(sl)});
        }
        std::sort(shift_cands.begin(), shift_cands.end());

        auto scan_r2_r3_for_shifted = [&](u64 target_u, uint8_t post_op, uint8_t post_r,
                                          bool post_rev) -> void {
            if (target_u < 2 || target_u > vl_u || ws->r2.r2_vals.empty() || best_cost <= 7) return;
            const auto& R2V = ws->r2.r2_vals;
            const size_t NR2 = R2V.size();
            const u64 cross_s = (max_budget >= 9 && best_cost > 9)
                                    ? vr1_max
                                    : ((max_budget >= 8 && best_cost > 8) ? v_max : 0ULL);

            auto emit_shifted_r2r3 = [&](u64 v2, u64 X, uint8_t op, bool rev_v2_x,
                                         u64 d_val, int d_sign) -> bool {
                const uint8_t* pv = nullptr;
                const uint16_t* pr1 = nullptr;
                int d_extra = 0;
                if (d_sign != 0) {
                    if (d_val <= v_max) pv = v_map.find(static_cast<i64>(d_val));
                    if (pv != nullptr) d_extra = 1;
                    else if (d_val <= r1_max && (pr1 = r1_map.find(static_cast<i64>(d_val))) != nullptr)
                        d_extra = 2;
                    else return false;
                }
                uint32_t rec2 = 0;
                if (!ws->r2.find(v2, rec2)) return false;
                std::vector<Instr> seq;
                seq.reserve(10);
                uint8_t rx = reconstruct_le_3(X, s0, s1, seq);
                if (rx == INVALID_REG) return false;
                if (static_cast<int>(seq.size()) + 4 + d_extra >= best_cost) return false;
                emit_r2_recipe(rec2, s1, seq);
                if (!rev_v2_x) seq.push_back({op, s1, rx, s0});
                else seq.push_back({op, rx, s1, s0});
                if (d_sign != 0) {
                    uint8_t dop = (d_sign > 0) ? OP_ADD : OP_SUB;
                    if (pv != nullptr) {
                        seq.push_back({dop, s0, *pv, s0});
                    } else {
                        const R1Entry& ed = r1_entries[*pr1];
                        seq.push_back({ed.op, ed.ra, ed.rb, s1});
                        seq.push_back({dop, s0, s1, s0});
                    }
                }
                if (!post_rev) seq.push_back({post_op, s0, post_r, s0});
                else seq.push_back({post_op, post_r, s0, s0});
                return try_accept(seq);
            };

            auto chk_s = [&](u64 v2, u64 X, uint8_t op, bool rev, u64 d, int d_sign) {
                if (d == 0 || d > cross_s) return;
                if (!vr1_bloom_may_contain(d)) return;
                if (best_cost <= 9 && d > v_max) return;
                emit_shifted_r2r3(v2, X, op, rev, d, d_sign);
            };

            // v2 + X ≈ target_u
            {
                size_t j = static_cast<size_t>(
                    std::upper_bound(S.begin(), S.end(),
                                     static_cast<u64>(std::min<u128>(vl128, static_cast<u128>(target_u) + cross_s))) -
                    S.begin());
                if (j > 0) --j;
                for (size_t i = 0; i < NR2 && best_cost > 7; ++i) {
                    const u64 a = R2V[i];
                    if (static_cast<u128>(a) > static_cast<u128>(target_u) + cross_s) break;
                    while (j > 0 && a + Sd[j] > target_u) --j;
                    const u64 s = a + Sd[j];
                    if (s == target_u) {
                        emit_shifted_r2r3(a, Sd[j], OP_ADD, false, 0, 0);
                    } else if (cross_s > 0 && best_cost > 8) {
                        if (s < target_u) chk_s(a, Sd[j], OP_ADD, false, target_u - s, +1);
                        else if (s <= vl_u) chk_s(a, Sd[j], OP_ADD, false, s - target_u, -1);
                        if (j + 1 < N && best_cost > 8) {
                            const u64 s2 = a + Sd[j + 1];
                            if (s2 <= vl_u && s2 > target_u)
                                chk_s(a, Sd[j + 1], OP_ADD, false, s2 - target_u, -1);
                        }
                    }
                }
            }
            // X - v2 ≈ target_u
            if (best_cost > 7) {
                const u64 sx = (target_u > cross_s) ? (target_u - cross_s) : 0ULL;
                size_t j = static_cast<size_t>(std::lower_bound(S.begin(), S.end(), sx) - S.begin());
                for (size_t i = 0; i < NR2 && best_cost > 7; ++i) {
                    const u64 a = R2V[i];
                    const u64 want = target_u + a;
                    if (static_cast<u128>(want) > vl128 + cross_s) break;
                    while (j < N && Sd[j] < want) ++j;
                    if (j < N) {
                        if (Sd[j] == want) emit_shifted_r2r3(a, Sd[j], OP_SUB, true, 0, 0);
                        else if (cross_s > 0 && best_cost > 8)
                            chk_s(a, Sd[j], OP_SUB, true, Sd[j] - want, -1);
                    }
                    if (j > 0 && cross_s > 0 && best_cost > 8 && Sd[j - 1] > a) {
                        chk_s(a, Sd[j - 1], OP_SUB, true, want - Sd[j - 1], +1);
                    }
                }
            }
            // v2 * X ≈ target_u
            if (best_cost > 7) {
                size_t j = static_cast<size_t>(
                    std::upper_bound(S.begin(), S.end(),
                                     static_cast<u64>(std::min<u128>(vl128, (static_cast<u128>(target_u) + cross_s) / 2 + 1))) -
                    S.begin());
                if (j >= N) j = N - 1;
                for (size_t i = 0; i < NR2 && best_cost > 7; ++i) {
                    const u64 a = R2V[i];
                    if (a < 2) continue;
                    if (static_cast<u128>(a) * Sd[0] > static_cast<u128>(target_u) + cross_s) break;
                    while (j > 0 && static_cast<u128>(a) * Sd[j] > static_cast<u128>(target_u)) --j;
                    const u128 pr = static_cast<u128>(a) * Sd[j];
                    if (pr == static_cast<u128>(target_u)) {
                        emit_shifted_r2r3(a, Sd[j], OP_MUL, false, 0, 0);
                    } else if (cross_s > 0 && best_cost > 8) {
                        if (pr < static_cast<u128>(target_u)) {
                            u128 diff = static_cast<u128>(target_u) - pr;
                            if (diff <= cross_s)
                                chk_s(a, Sd[j], OP_MUL, false, static_cast<u64>(diff), +1);
                        } else if (pr <= vl128) {
                            u128 diff = pr - static_cast<u128>(target_u);
                            if (diff <= cross_s)
                                chk_s(a, Sd[j], OP_MUL, false, static_cast<u64>(diff), -1);
                        }
                        if (j + 1 < N && best_cost > 8) {
                            const u128 pr2 = static_cast<u128>(a) * Sd[j + 1];
                            if (pr2 <= vl128 && pr2 > static_cast<u128>(target_u)) {
                                u128 diff = pr2 - static_cast<u128>(target_u);
                                if (diff <= cross_s)
                                    chk_s(a, Sd[j + 1], OP_MUL, false, static_cast<u64>(diff), -1);
                            }
                        }
                    }
                }
            }
        };

        // Run ultra-fast shift-reduced R2 op R3 on the 6 closest c where |T - c| < T/2!
        for (size_t k = 0; k < shift_cands.size() && k < 6 && best_cost > 7 && !time_up(); ++k) {
            if (shift_cands[k].first >= (T >> 1)) break;
            uint8_t sl = shift_cands[k].second;
            const u64 c = static_cast<u64>(pvals[sl]);
            if (T > c) scan_r2_r3_for_shifted(T - c, OP_ADD, pregs[sl], false);
            else if (c > T) scan_r2_r3_for_shifted(c - T, OP_SUB, pregs[sl], true);
        }
        if (best_cost <= 7) return true;

        // ---------- 8-op R3 op R4 Scaled Scans (ONLY if best_cost > 7 and max_budget >= 8!) ----------
        if (max_budget < 8 || best_cost <= 8) return !best_ops.empty();

        // Helper: exact X + Y, X - Y, or X * Y == target_u with trailing single op on s0 (pure 64-bit for +/-!)
        auto scan_exact_op_with_post = [&](u64 target_u, uint8_t post_op, uint8_t post_r,
                                           bool post_rev, bool also_mul) -> bool {
            if (target_u < 1 || target_u > vl_u || best_cost <= 8) return false;
            auto emit_post = [&](u64 X, u64 Y, uint8_t xy_op) -> bool {
                std::vector<Instr> seq;
                seq.reserve(9);
                uint8_t rx = reconstruct_le_3(X, s0, s1, seq);
                if (rx == INVALID_REG) return false;
                uint8_t ry = (X == Y && xy_op != OP_SUB) ? rx : reconstruct_le_3(Y, s1, s2, seq);
                if (ry == INVALID_REG) return false;
                seq.push_back({xy_op, rx, ry, s0});
                if (!post_rev) seq.push_back({post_op, s0, post_r, s0});
                else seq.push_back({post_op, post_r, s0, s0});
                return try_accept(seq);
            };
            // Exact X + Y == target_u
            {
                size_t j = static_cast<size_t>(
                    std::upper_bound(S.begin(), S.end(), target_u) - S.begin());
                if (j > 0) --j;
                const u64 half_u = target_u >> 1;
                for (size_t i = 0; i <= j; ++i) {
                    const u64 X = Sd[i];
                    if (X > half_u) break;
                    while (j > i && X + Sd[j] > target_u) --j;
                    if (X + Sd[j] == target_u) {
                        if (emit_post(X, Sd[j], OP_ADD) && best_cost <= 8) return true;
                    }
                }
            }
            // Exact X - Y == target_u
            {
                size_t i = static_cast<size_t>(
                    std::lower_bound(S.begin(), S.end(), target_u + 1) - S.begin());
                for (size_t j = 0; j < N && i < N; ++j) {
                    const u64 want = target_u + Sd[j];
                    if (want > vl_u) break;
                    while (i < N && Sd[i] < want) ++i;
                    if (i < N && Sd[i] == want) {
                        if (emit_post(Sd[i], Sd[j], OP_SUB) && best_cost <= 8) return true;
                    }
                }
            }
            // Exact X * Y == target_u (huge win when target_u = |T - c| is 5-15 bits smaller than T!)
            if (also_mul && best_cost > 8 && target_u >= 4) {
                const u64 sq_u = exact_uisqrt(target_u);
                size_t j = static_cast<size_t>(
                    std::upper_bound(S.begin(), S.end(), target_u / 2) - S.begin());
                if (j >= N) j = N - 1;
                for (size_t i = 0; i < N; ++i) {
                    const u64 X = Sd[i];
                    if (X < 2) continue;
                    if (X > sq_u) break;
                    if (j < i) break;
                    while (j > i && static_cast<u128>(X) * Sd[j] > static_cast<u128>(target_u)) --j;
                    if (static_cast<u128>(X) * Sd[j] == static_cast<u128>(target_u)) {
                        if (emit_post(X, Sd[j], OP_MUL) && best_cost <= 8) return true;
                    }
                }
            }
            return best_cost <= 8;
        };

        // 8A. Exact-Division Trick: T * d = X (+,-,*) Y (2 <= d <= 64, up to 12 values, T*d <= vl)
        for (uint8_t sl : small_d_slots) {
            if (best_cost <= 8 || time_up()) break;
            const u64 d = static_cast<u64>(pvals[sl]);
            const u128 td = static_cast<u128>(T) * d;
            if (td <= vl128) {
                scan_exact_op_with_post(static_cast<u64>(td), OP_DIV, pregs[sl], false, true);
            }
        }
        if (best_cost <= 8) return true;

        // 8B. Exact Divisor: T / d = X (+,-,*) Y (d in V_snap, d >= 2, T % d == 0)
        for (uint8_t sl : all_ge2_slots) {
            if (best_cost <= 8 || time_up()) break;
            i64 q, rem;
            pfast[sl].divmod(T_i64, q, rem);
            if (rem == 0 && q >= 2) {
                scan_exact_op_with_post(static_cast<u64>(q), OP_MUL, pregs[sl], false, true);
            }
        }
        if (best_cost <= 8) return true;

        // 8C. Target-Closest & Large-Shift: T +- c = X (+,-,*) Y!
        {
            std::array<uint8_t, 64> seen_sl{};
            std::vector<uint8_t> picked_shifts;
            picked_shifts.reserve(14);
            for (size_t k = 0; k < shift_cands.size() && picked_shifts.size() < 10; ++k) {
                uint8_t sl = shift_cands[k].second;
                seen_sl[sl] = 1;
                picked_shifts.push_back(sl);
            }
            for (uint8_t sl : large_c_slots) {
                if (picked_shifts.size() >= 14) break;
                if (!seen_sl[sl]) {
                    seen_sl[sl] = 1;
                    picked_shifts.push_back(sl);
                }
            }

            for (uint8_t sl : picked_shifts) {
                if (best_cost <= 8 || time_up()) break;
                const u64 c = static_cast<u64>(pvals[sl]);
                if (T > c) {
                    scan_exact_op_with_post(T - c, OP_ADD, pregs[sl], false, true);
                } else if (c > T) {
                    scan_exact_op_with_post(c - T, OP_SUB, pregs[sl], true, true);
                }
                if (best_cost > 8 && static_cast<u128>(T) + c <= vl128) {
                    scan_exact_op_with_post(T + c, OP_SUB, pregs[sl], false, false);
                }
            }
        }
        if (best_cost <= 8) return true;

        // 8D. Scaled Linear: T = X +- c * Y (or c * Y - X), up to 32 multipliers c in V_snap
        // Pure 64-bit inner loops (since y_lim <= vl / c guarantees c * Y <= vl < 2^63!)
        // Order multipliers by smallest y_lim first (medium/large c finish in < 0.5 ms each!).
        auto emit_scaled = [&](u64 X, u64 Y, uint8_t rc, int mode, u64 d_val, int d_sign) -> bool {
            const uint8_t* pv = nullptr;
            if (d_sign != 0) {
                if (d_val > v_max) return false;
                pv = v_map.find(static_cast<i64>(d_val));
                if (pv == nullptr) return false;
            }
            std::vector<Instr> seq;
            seq.reserve(10);
            uint8_t ry = reconstruct_le_3(Y, s0, s1, seq);
            if (ry == INVALID_REG) return false;
            seq.push_back({OP_MUL, ry, rc, s0});  // s0 = c * Y (<= vl)
            uint8_t rx = reconstruct_le_3(X, s1, s2, seq);
            if (rx == INVALID_REG) return false;
            if (mode == 0) seq.push_back({OP_ADD, rx, s0, s0});
            else if (mode == 1) seq.push_back({OP_SUB, rx, s0, s0});
            else seq.push_back({OP_SUB, s0, rx, s0});
            if (d_sign != 0) {
                seq.push_back({(d_sign > 0) ? OP_ADD : OP_SUB, s0, *pv, s0});
            }
            return try_accept(seq);
        };

        // Order mult_c_slots descending by c (fastest / smallest prefix first!)
        std::vector<uint8_t> ord_mult = mult_c_slots;
        std::sort(ord_mult.begin(), ord_mult.end(),
                  [&](uint8_t a, uint8_t b) { return pvals[a] > pvals[b]; });

        const bool want_9_scaled = (max_budget >= 9);
        const u64 T_plus_v = (static_cast<u128>(T) + v_max > vl128) ? vl_u : (T + v_max);
        const size_t jx_start_m0 = [&]() {
            size_t p = static_cast<size_t>(std::upper_bound(S.begin(), S.end(), T_plus_v) - S.begin());
            return (p > 0) ? (p - 1) : 0;
        }();
        const size_t ix_start_m1 = static_cast<size_t>(
            std::lower_bound(S.begin(), S.end(), (T > v_max) ? (T - v_max) : 0ULL) - S.begin());

        for (uint8_t sl : ord_mult) {
            if (best_cost <= 8 || time_up()) break;
            const u64 c = static_cast<u64>(pvals[sl]);
            const uint8_t rc = pregs[sl];
            const u64 max_y_vl = vl_u / c;
            if (Sd[0] > max_y_vl) continue;

            // Mode 0: X + c * Y == T (pure 64-bit!)
            {
                const u64 y_lim = std::min(max_y_vl, T_plus_v / c);
                const size_t ny = static_cast<size_t>(
                    std::upper_bound(S.begin(), S.end(), y_lim) - S.begin());
                size_t jx = jx_start_m0;
                const bool chk9 = want_9_scaled && best_cost > 9;
                for (size_t iy = 0; iy < ny && best_cost > 8; ++iy) {
                    const u64 cy = c * Sd[iy];  // <= vl_u, zero overflow!
                    while (jx > 0 && Sd[jx] + cy > T) --jx;
                    const u64 s = Sd[jx] + cy;
                    if (s == T) {
                        emit_scaled(Sd[jx], Sd[iy], rc, 0, 0, 0);
                    } else if (chk9 && best_cost > 9) {
                        if (s < T) {
                            const u64 d = T - s;
                            if (d <= v_max && vr1_bloom_may_contain(d))
                                emit_scaled(Sd[jx], Sd[iy], rc, 0, d, +1);
                        } else if (s <= vl_u) {
                            const u64 d = s - T;
                            if (d <= v_max && vr1_bloom_may_contain(d))
                                emit_scaled(Sd[jx], Sd[iy], rc, 0, d, -1);
                        }
                        if (jx + 1 < N && best_cost > 9) {
                            const u64 s2 = Sd[jx + 1] + cy;
                            if (s2 <= vl_u && s2 > T) {
                                const u64 d = s2 - T;
                                if (d <= v_max && vr1_bloom_may_contain(d))
                                    emit_scaled(Sd[jx + 1], Sd[iy], rc, 0, d, -1);
                            }
                        }
                    }
                }
            }
            if (best_cost <= 8) break;

            // Mode 1: X - c * Y == T  <=>  X == T + c * Y (pure 64-bit!)
            if (static_cast<u128>(T) + static_cast<u128>(c) * Sd[0] <= vl128 + v_max) {
                const u64 y_lim = std::min(
                    max_y_vl, static_cast<u64>((vl128 + v_max - static_cast<u128>(T)) / c));
                const size_t ny = static_cast<size_t>(
                    std::upper_bound(S.begin(), S.end(), y_lim) - S.begin());
                size_t ix = ix_start_m1;
                const bool chk9 = want_9_scaled && best_cost > 9;
                for (size_t iy = 0; iy < ny && best_cost > 8; ++iy) {
                    const u64 cy = c * Sd[iy];
                    const u64 want = T + cy;
                    if (static_cast<u128>(want) > vl128 + v_max) break;
                    while (ix < N && Sd[ix] < want) ++ix;
                    if (ix < N) {
                        if (Sd[ix] == want) {
                            emit_scaled(Sd[ix], Sd[iy], rc, 1, 0, 0);
                        } else if (chk9 && best_cost > 9) {
                            const u64 d = Sd[ix] - want;
                            if (d <= v_max && vr1_bloom_may_contain(d))
                                emit_scaled(Sd[ix], Sd[iy], rc, 1, d, -1);
                        }
                    }
                    if (ix > 0 && chk9 && best_cost > 9 && Sd[ix - 1] > cy) {
                        const u64 d = want - Sd[ix - 1];
                        if (d <= v_max && vr1_bloom_may_contain(d))
                            emit_scaled(Sd[ix - 1], Sd[iy], rc, 1, d, +1);
                    }
                }
            }
            if (best_cost <= 8) break;

            // Mode 2: c * Y - X == T  <=>  X == c * Y - T (pure 64-bit!)
            {
                const u64 y_lo_val = (T > v_max) ? ((T - v_max) / c) : 0ULL;
                const size_t iy_lo = static_cast<size_t>(
                    std::lower_bound(S.begin(), S.end(), y_lo_val) - S.begin());
                const size_t iy_hi = static_cast<size_t>(
                    std::upper_bound(S.begin(), S.end(), max_y_vl) - S.begin());
                size_t ix = 0;
                const bool chk9 = want_9_scaled && best_cost > 9;
                for (size_t iy = iy_lo; iy < iy_hi && best_cost > 8; ++iy) {
                    const u64 cy = c * Sd[iy];
                    if (cy <= T) continue;
                    const u64 want = cy - T;
                    while (ix < N && Sd[ix] < want) ++ix;
                    if (ix < N) {
                        if (Sd[ix] == want) {
                            emit_scaled(Sd[ix], Sd[iy], rc, 2, 0, 0);
                        } else if (chk9 && best_cost > 9 && cy > Sd[ix]) {
                            const u64 d = Sd[ix] - want;
                            if (d <= v_max && vr1_bloom_may_contain(d))
                                emit_scaled(Sd[ix], Sd[iy], rc, 2, d, +1);
                        }
                    }
                    if (ix > 0 && chk9 && best_cost > 9) {
                        const u64 d = want - Sd[ix - 1];
                        if (d <= v_max && vr1_bloom_may_contain(d))
                            emit_scaled(Sd[ix - 1], Sd[iy], rc, 2, d, -1);
                    }
                }
            }
        }

        return !best_ops.empty();
    }

    // ---------- Fast Backward Beam Fallback (for Mode 2 uncovered targets with cost > 9) ----------
    struct BeamNode {
        i64 val;
        int32_t parent;
        uint8_t step_op;   // 0=add_v, 1=sub_v, 2=rsub_v, 3=mul_v, 4=div_v, 5=double, 6=square, 7=mul_r1, 8=add_r1, 9=sub_r1
        uint16_t aux_idx;  // slot in pvals or idx in r1_vals
    };

    bool build_binary_into_s0(i64 target, std::vector<Instr>& out) const {
        out.clear();
        if (target < 1 || target > vl || pvals.empty()) return false;
        if (const uint8_t* pr = v_map.find(target)) {
            (void)pr;
            return true;
        }
        // Get register holding 1 (in V_snap or emit r0/r0 -> s1)
        uint8_t r_one = INVALID_REG;
        if (const uint8_t* p1 = v_map.find(1LL)) {
            r_one = *p1;
        } else {
            out.push_back({OP_DIV, pregs[0], pregs[0], s1});
            r_one = s1;
        }
        if (target == 1) return true;
        int top_bit = bitlen_i64(target) - 1;
        // Start with 1 in s0:
        bool s0_has_val = false;
        // Handle top 2 bits carefully
        if (top_bit == 1) {
            out.push_back({OP_ADD, r_one, r_one, s0});
            s0_has_val = true;
            if (target & 1LL) out.push_back({OP_ADD, s0, r_one, s0});
            return true;
        }
        // Build from MSB: bit top_bit is 1
        // Next bit (top_bit - 1): start with 2 in s0
        out.push_back({OP_ADD, r_one, r_one, s0});
        s0_has_val = true;
        if ((target >> (top_bit - 1)) & 1LL) {
            out.push_back({OP_ADD, s0, r_one, s0});
        }
        for (int b = top_bit - 2; b >= 0; --b) {
            out.push_back({OP_ADD, s0, s0, s0});
            if ((target >> b) & 1LL) {
                out.push_back({OP_ADD, s0, r_one, s0});
            }
        }
        (void)s0_has_val;
        return verify_scratch_snippet(base_regs, base_def, R, vl, scratch_mask, out, target);
    }

    bool search_backward_beam_fallback(
        i64 T, int max_cost, int beam_w, std::vector<Instr>& best_ops,
        double deadline_sec = 1e18,
        const std::chrono::steady_clock::time_point* t_start = nullptr) const {
        best_ops.clear();
        if (T < 1 || T > vl) return false;
        if (max_cost <= 0) return false;

        auto time_up = [&]() -> bool {
            if (!t_start) return false;
            double el =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - *t_start).count();
            return el >= deadline_sec;
        };

        int best_cost = max_cost + 1;
        auto try_accept = [&](std::vector<Instr>& cand) -> bool {
            int c = static_cast<int>(cand.size());
            if (c >= best_cost) return false;
            if (!verify_scratch_snippet(base_regs, base_def, R, vl, scratch_mask, cand, T)) return false;
            best_cost = c;
            best_ops = std::move(cand);
            return true;
        };

        std::vector<BeamNode> pool;
        pool.reserve(static_cast<size_t>(beam_w) * static_cast<size_t>(std::min(max_cost, 16)) + 64);
        pool.push_back({T, -1, 0, 0});

        auto emit_path = [&](int32_t nid, u64 leaf_val) -> bool {
            std::vector<Instr> seq;
            seq.reserve(static_cast<size_t>(max_cost + 2));
            uint8_t cur_r = reconstruct_le_3(leaf_val, s0, s1, seq);
            if (cur_r == INVALID_REG) return false;

            // Walk back from nid to root 0 (each step transforms child -> parent!)
            int32_t cur = nid;
            while (cur > 0) {
                const BeamNode& bn = pool[static_cast<size_t>(cur)];
                // Ensure current value is in s0 when needed
                if (bn.step_op == 0) {  // parent = child + c
                    seq.push_back({OP_ADD, cur_r, pregs[bn.aux_idx], s0});
                } else if (bn.step_op == 1) {  // parent = child - c
                    seq.push_back({OP_SUB, cur_r, pregs[bn.aux_idx], s0});
                } else if (bn.step_op == 2) {  // parent = c - child
                    seq.push_back({OP_SUB, pregs[bn.aux_idx], cur_r, s0});
                } else if (bn.step_op == 3) {  // parent = child * c
                    seq.push_back({OP_MUL, cur_r, pregs[bn.aux_idx], s0});
                } else if (bn.step_op == 4) {  // parent = child / c
                    seq.push_back({OP_DIV, cur_r, pregs[bn.aux_idx], s0});
                } else if (bn.step_op == 5) {  // parent = child + child
                    seq.push_back({OP_ADD, cur_r, cur_r, s0});
                } else if (bn.step_op == 6) {  // parent = child * child
                    seq.push_back({OP_MUL, cur_r, cur_r, s0});
                } else if (bn.step_op == 7) {  // parent = child * r1
                    const R1Entry& e = r1_entries[bn.aux_idx];
                    seq.push_back({e.op, e.ra, e.rb, s1});
                    seq.push_back({OP_MUL, cur_r, s1, s0});
                } else if (bn.step_op == 8) {  // parent = child + r1
                    const R1Entry& e = r1_entries[bn.aux_idx];
                    seq.push_back({e.op, e.ra, e.rb, s1});
                    seq.push_back({OP_ADD, cur_r, s1, s0});
                } else if (bn.step_op == 9) {  // parent = child - r1
                    const R1Entry& e = r1_entries[bn.aux_idx];
                    seq.push_back({e.op, e.ra, e.rb, s1});
                    seq.push_back({OP_SUB, cur_r, s1, s0});
                }
                cur_r = s0;
                cur = bn.parent;
            }
            return try_accept(seq);
        };

        std::vector<std::vector<int32_t>> layers(static_cast<size_t>(max_cost + 1));
        layers[0].push_back(0);
        ws->beam_seen.clear();
        ws->beam_seen.insert(T);

        // Select top 16 diverse multipliers from R1 for 2-op jumps
        std::vector<uint16_t> top_r1;
        if (!r1_vals.empty()) {
            std::vector<uint16_t> r1_ord(r1_vals.size());
            for (size_t i = 0; i < r1_vals.size(); ++i) r1_ord[i] = static_cast<uint16_t>(i);
            std::sort(r1_ord.begin(), r1_ord.end(),
                      [&](uint16_t a, uint16_t b) { return r1_vals[a] > r1_vals[b]; });
            for (size_t k = 0; k < std::min<size_t>(24, r1_ord.size()); ++k) {
                if (r1_vals[r1_ord[k]] >= 16) top_r1.push_back(r1_ord[k]);
            }
        }

        const i128 vl128 = static_cast<i128>(vl);
        const size_t K = pvals.size();

        for (int depth = 0; depth < max_cost && depth + 1 < best_cost; ++depth) {
            if (time_up()) break;
            auto& cur_layer = layers[static_cast<size_t>(depth)];
            if (cur_layer.empty()) continue;

            // Prune layer to beam_w smallest values
            if (static_cast<int>(cur_layer.size()) > beam_w) {
                std::nth_element(cur_layer.begin(), cur_layer.begin() + beam_w, cur_layer.end(),
                                 [&](int32_t a, int32_t b) {
                                     return pool[static_cast<size_t>(a)].val <
                                            pool[static_cast<size_t>(b)].val;
                                 });
                cur_layer.resize(static_cast<size_t>(beam_w));
            }

            // Check R3 terminal for every node in layer
            if (depth + 3 < best_cost) {
                for (int32_t nid : cur_layer) {
                    u64 v = static_cast<u64>(pool[static_cast<size_t>(nid)].val);
                    if (in_S(v)) {
                        emit_path(nid, v);
                        if (best_cost <= depth + 3) break;
                    }
                }
            }
            if (depth + 1 >= best_cost) break;

            auto push_next = [&](int next_d, i64 nv, int32_t par, uint8_t sop, uint16_t aux) {
                if (next_d >= best_cost || next_d > max_cost) return;
                if (nv < 1 || nv > vl) return;
                if (!ws->beam_seen.insert(nv)) return;
                int32_t cid = static_cast<int32_t>(pool.size());
                pool.push_back({nv, par, sop, aux});
                layers[static_cast<size_t>(next_d)].push_back(cid);
            };

            for (int32_t nid : cur_layer) {
                const i64 x = pool[static_cast<size_t>(nid)].val;
                // Self-ops
                if ((x & 1LL) == 0 && x >= 2) push_next(depth + 1, x >> 1, nid, 5, 0);
                if (x >= 4) {
                    i64 sr = exact_isqrt(x);
                    if (static_cast<i128>(sr) * sr == static_cast<i128>(x))
                        push_next(depth + 1, sr, nid, 6, 0);
                }
                // 1-op transitions with V_snap
                for (size_t sl = 0; sl < K; ++sl) {
                    const i64 c = pvals[sl];
                    if (x > c) push_next(depth + 1, x - c, nid, 0, static_cast<uint16_t>(sl));
                    if (static_cast<i128>(x) + c <= vl128)
                        push_next(depth + 1, x + c, nid, 1, static_cast<uint16_t>(sl));
                    if (c > x) push_next(depth + 1, c - x, nid, 2, static_cast<uint16_t>(sl));
                    if (c >= 2) {
                        i64 q, rem;
                        pfast[sl].divmod(x, q, rem);
                        if (rem == 0 && q >= 1) {
                            push_next(depth + 1, q, nid, 3, static_cast<uint16_t>(sl));
                        } else if (depth + 2 < best_cost && q >= 1) {
                            // 2-op jump: x = q*c + rem or (q+1)*c - (c-rem) if rem in V_snap
                            if (rem <= static_cast<i64>(v_max)) {
                                if (const uint8_t* pr = v_map.find(rem)) {
                                    // child q -> q*c -> q*c + rem = x (2 ops)
                                    // Represent via intermediate node x - rem (1 op from x)
                                    (void)pr;
                                    push_next(depth + 1, x - rem, nid, 0,
                                              static_cast<uint16_t>(std::lower_bound(pvals.begin(), pvals.end(), rem) - pvals.begin()));
                                }
                            }
                            i64 rem2 = c - rem;
                            if (rem2 <= static_cast<i64>(v_max) && static_cast<i128>(x) + rem2 <= vl128) {
                                if (v_map.find(rem2) != nullptr) {
                                    push_next(depth + 1, x + rem2, nid, 1,
                                              static_cast<uint16_t>(std::lower_bound(pvals.begin(), pvals.end(), rem2) - pvals.begin()));
                                }
                            }
                        }
                        if (c <= 64) {
                            i128 xc = static_cast<i128>(x) * c;
                            if (xc <= vl128)
                                push_next(depth + 1, static_cast<i64>(xc), nid, 4, static_cast<uint16_t>(sl));
                        }
                    }
                }
                // 2-op exact divisor jumps with large R1
                if (depth + 2 < best_cost) {
                    for (uint16_t ri : top_r1) {
                        i64 m = r1_vals[ri];
                        if (m > x) continue;
                        i64 q, rem;
                        r1_fast[ri].divmod(x, q, rem);
                        if (rem == 0 && q >= 1) {
                            push_next(depth + 2, q, nid, 7, ri);
                        }
                    }
                }
            }
        }

        return !best_ops.empty();
    }
};

// ---------- Mode 1: Zero-Setup SSA Leaf-Batch LNS ----------

struct LeafTargetInfo {
    i64 target = 0;
    int excl_cost = 0;
    bool is_pure_leaf = false;
};

static std::vector<LeafTargetInfo> extract_leaf_targets(const Puzzle& p,
                                                        const std::vector<Instr>& prog) {
    std::vector<LeafTargetInfo> out;
    std::vector<SsaNode> nodes;
    if (!extract_ssa_dag(p, prog, nodes)) return out;

    const int N = static_cast<int>(nodes.size());
    const int n_sv = static_cast<int>(p.starting_values.size());

    // Compute SSA out-degree (number of downstream consumers in the DAG)
    std::vector<int> out_deg(N, 0);
    for (int u = n_sv; u < N; ++u) {
        if (nodes[u].in_a >= 0) ++out_deg[nodes[u].in_a];
        if (nodes[u].in_b >= 0 && nodes[u].in_b != nodes[u].in_a) ++out_deg[nodes[u].in_b];
    }

    std::vector<i64> sv_sorted = p.starting_values;
    std::sort(sv_sorted.begin(), sv_sorted.end());

    std::vector<i64> uniq_targets = p.targets;
    std::sort(uniq_targets.begin(), uniq_targets.end());
    uniq_targets.erase(std::unique(uniq_targets.begin(), uniq_targets.end()), uniq_targets.end());

    // Map each target value -> all SSA nodes producing it
    std::unordered_map<i64, std::vector<int>> target_nodes;
    target_nodes.reserve(uniq_targets.size() * 2 + 8);
    for (int u = n_sv; u < N; ++u) {
        if (nodes[u].is_target) {
            target_nodes[nodes[u].val].push_back(u);
        }
    }

    for (i64 T : uniq_targets) {
        if (std::binary_search(sv_sorted.begin(), sv_sorted.end(), T)) continue;
        auto it = target_nodes.find(T);
        if (it == target_nodes.end() || it->second.empty()) continue;

        // Check if target's exclusive cone has NO downstream readers (all producing nodes have out_deg == 0)
        bool pure_leaf = true;
        for (int u : it->second) {
            if (out_deg[u] > 0) {
                pure_leaf = false;
                break;
            }
        }
        if (!pure_leaf) continue;

        auto p_without = run_dce_excluding_one(p, prog, T);
        int excl = static_cast<int>(prog.size()) - static_cast<int>(p_without.size());
        if (excl >= 6) {
            out.push_back({T, excl, true});
        }
    }

    std::sort(out.begin(), out.end(), [](const LeafTargetInfo& a, const LeafTargetInfo& b) {
        if (a.excl_cost != b.excl_cost) return a.excl_cost > b.excl_cost;
        return a.target > b.target;
    });
    return out;
}

static size_t count_distinct_defined(int R, const i64 regs[64], const uint8_t def[64]) {
    std::unordered_set<i64> s;
    for (int r = 0; r < R; ++r) {
        if (def[r]) s.insert(regs[r]);
    }
    return s.size();
}

// Try remapping a snippet (written in terms of old_regs + old_scratch) onto a new register state
// (new_regs, new_def) using 3 new scratch registers disjoint from all needed V_snap values!
static bool try_remap_batch_onto_end_state(
    int R, i64 vl,
    const i64 old_regs[64], u64 old_scratch_mask,
    const i64 new_regs[64], const uint8_t new_def[64],
    const std::vector<std::vector<Instr>>& snippets,
    const std::vector<i64>& snippet_targets,
    std::vector<Instr>& out_all_ops,
    std::vector<uint8_t>& out_ok_mask) {
    out_all_ops.clear();
    out_ok_mask.assign(snippets.size(), 0);

    // Map value -> reg in new_regs
    std::unordered_map<i64, uint8_t> new_val_to_reg;
    new_val_to_reg.reserve(128);
    for (int r = 0; r < R; ++r) {
        if (new_def[r] && new_val_to_reg.find(new_regs[r]) == new_val_to_reg.end()) {
            new_val_to_reg.emplace(new_regs[r], static_cast<uint8_t>(r));
        }
    }

    // Collect which snippets have ALL their read V_snap values available in new_regs
    u64 used_new_v_mask = 0ULL;
    std::vector<std::array<uint8_t, 64>> per_snip_map(snippets.size());

    for (size_t idx = 0; idx < snippets.size(); ++idx) {
        std::array<uint8_t, 64> rmap;
        rmap.fill(INVALID_REG);
        bool ok = true;
        u64 snip_need_mask = 0ULL;
        for (const auto& ins : snippets[idx]) {
            uint8_t srcs[2] = {ins.i, ins.j};
            for (uint8_t sr : srcs) {
                if ((old_scratch_mask >> sr) & 1ULL) continue;
                if (rmap[sr] != INVALID_REG) continue;
                i64 val = old_regs[sr];
                auto it = new_val_to_reg.find(val);
                if (it == new_val_to_reg.end()) {
                    ok = false;
                    break;
                }
                rmap[sr] = it->second;
                snip_need_mask |= (1ULL << it->second);
            }
            if (!ok) break;
        }
        if (ok) {
            // Check if at least 3 scratch registers remain outside (used_new_v_mask | snip_need_mask)
            u64 cand_mask = used_new_v_mask | snip_need_mask;
            int free_cnt = R - __builtin_popcountll(cand_mask);
            if (free_cnt >= 3) {
                out_ok_mask[idx] = 1;
                used_new_v_mask = cand_mask;
                per_snip_map[idx] = rmap;
            }
        }
    }

    // Pick 3 new scratch registers outside used_new_v_mask
    uint8_t ns[3] = {INVALID_REG, INVALID_REG, INVALID_REG};
    int nsc = 0;
    for (int r = 0; r < R && nsc < 3; ++r) {
        if (((used_new_v_mask >> r) & 1ULL) == 0ULL && !new_def[r]) ns[nsc++] = static_cast<uint8_t>(r);
    }
    for (int r = 0; r < R && nsc < 3; ++r) {
        if (((used_new_v_mask >> r) & 1ULL) == 0ULL && new_def[r]) ns[nsc++] = static_cast<uint8_t>(r);
    }
    if (nsc < 3) return false;

    // Extract the 3 old scratch reg indices in ascending order
    uint8_t os[3] = {INVALID_REG, INVALID_REG, INVALID_REG};
    int osc = 0;
    for (int r = 0; r < R && osc < 3; ++r) {
        if ((old_scratch_mask >> r) & 1ULL) os[osc++] = static_cast<uint8_t>(r);
    }
    if (osc < 3) return false;

    const u64 new_scratch_mask = (1ULL << ns[0]) | (1ULL << ns[1]) | (1ULL << ns[2]);
    bool any_ok = false;
    for (size_t idx = 0; idx < snippets.size(); ++idx) {
        if (!out_ok_mask[idx]) continue;
        auto& rmap = per_snip_map[idx];
        for (int k = 0; k < 3; ++k) rmap[os[k]] = ns[k];

        std::vector<Instr> remapped;
        remapped.reserve(snippets[idx].size());
        for (const auto& ins : snippets[idx]) {
            remapped.push_back({ins.op, rmap[ins.i], rmap[ins.j], rmap[ins.d]});
        }
        if (verify_scratch_snippet(new_regs, new_def, R, vl, new_scratch_mask, remapped,
                                   snippet_targets[idx])) {
            out_all_ops.insert(out_all_ops.end(), remapped.begin(), remapped.end());
            any_ok = true;
        } else {
            out_ok_mask[idx] = 0;
        }
    }
    return any_ok;
}

// Try timeline-splicing a single improved target snippet (written against old_regs + old_scratch)
// into P_without = DCE(cur, {target}) at the latest checkpoint t in [0..len(P_without)] where:
//   1) Every distinct V_snap value read by snippet exists in regs_at[t], AND
//   2) At least 3 registers NOT in (live_across[t] | read_mask_at_t) are free for (s0', s1', s2')!
// Returns true and updates `best_prog` if a verified strictly shorter program is found!
static bool try_timeline_splice_single_hit(
    const Puzzle& p, std::vector<Instr>& best_prog,
    i64 target, const std::vector<Instr>& snippet,
    const i64 old_regs[64], u64 old_scratch_mask) {
    const int R = p.registers;
    if (R < 4 || R > 64) return false;

    std::vector<Instr> p_wo = run_dce_excluding_one(p, best_prog, target);
    if (p_wo.size() + snippet.size() >= best_prog.size()) return false;
    std::vector<i64> ex1 = {target};
    if (!verify_program_excluding_set(p, p_wo, ex1)) return false;

    const size_t L = p_wo.size();

    // Collect distinct old V_snap registers actually read by snippet (usually <= 6!)
    std::vector<uint8_t> old_v_regs;
    std::vector<i64> old_v_vals;
    u64 seen_old = 0ULL;
    for (const auto& ins : snippet) {
        uint8_t srcs[2] = {ins.i, ins.j};
        for (uint8_t sr : srcs) {
            if ((old_scratch_mask >> sr) & 1ULL) continue;
            if (((seen_old >> sr) & 1ULL) == 0ULL) {
                seen_old |= (1ULL << sr);
                old_v_regs.push_back(sr);
                old_v_vals.push_back(old_regs[sr]);
            }
        }
    }

    uint8_t os[3] = {INVALID_REG, INVALID_REG, INVALID_REG};
    int osc = 0;
    for (int r = 0; r < R && osc < 3; ++r) {
        if ((old_scratch_mask >> r) & 1ULL) os[osc++] = static_cast<uint8_t>(r);
    }
    if (osc < 3) return false;

    // First try pinning all <= 8 read V_snap values to the end of p_wo via SSA reallocation!
    // Because P_base is a sub-DAG of p_wo, every read value exists in p_wo; pinning them guarantees
    // all <= 8 values are simultaneously live at t = len(p_wo) with zero interference!
    {
        std::vector<SsaNode> nodes;
        if (extract_ssa_dag(p, p_wo, nodes)) {
            const int n_sv = static_cast<int>(p.starting_values.size());
            const int N = static_cast<int>(nodes.size());
            std::vector<int> order;
            order.reserve(static_cast<size_t>(std::max(0, N - n_sv)));
            for (int u = n_sv; u < N; ++u) order.push_back(u);
            std::vector<Instr> pinned_pwo;
            if (allocate_ssa_lazy(p, nodes, order, pinned_pwo, &old_v_vals) &&
                pinned_pwo.size() <= p_wo.size() &&
                verify_program_excluding_set(p, pinned_pwo, ex1)) {
                i64 er[64];
                uint8_t ed[64];
                if (simulate_end_state(p, pinned_pwo, er, ed)) {
                    std::array<uint8_t, 64> rmap;
                    rmap.fill(INVALID_REG);
                    u64 read_mask = 0ULL;
                    bool all_ok = true;
                    for (size_t vi = 0; vi < old_v_regs.size(); ++vi) {
                        int found_r = -1;
                        for (int r = 0; r < R; ++r) {
                            if (ed[r] && er[r] == old_v_vals[vi]) {
                                found_r = r;
                                break;
                            }
                        }
                        if (found_r < 0) {
                            all_ok = false;
                            break;
                        }
                        rmap[old_v_regs[vi]] = static_cast<uint8_t>(found_r);
                        read_mask |= (1ULL << found_r);
                    }
                    if (all_ok) {
                        uint8_t ns[3] = {INVALID_REG, INVALID_REG, INVALID_REG};
                        int nsc = 0;
                        for (int r = 0; r < R && nsc < 3; ++r) {
                            if (((read_mask >> r) & 1ULL) == 0ULL && !ed[r])
                                ns[nsc++] = static_cast<uint8_t>(r);
                        }
                        for (int r = 0; r < R && nsc < 3; ++r) {
                            if (((read_mask >> r) & 1ULL) == 0ULL && ed[r])
                                ns[nsc++] = static_cast<uint8_t>(r);
                        }
                        if (nsc == 3) {
                            for (int k = 0; k < 3; ++k) rmap[os[k]] = ns[k];
                            std::vector<Instr> cand = pinned_pwo;
                            for (const auto& ins : snippet) {
                                cand.push_back({ins.op, rmap[ins.i], rmap[ins.j], rmap[ins.d]});
                            }
                            if (cand.size() < best_prog.size() && verify_program(p, cand)) {
                                auto polished = run_pass1(p, cand);
                                if (polished.size() < cand.size() && verify_program(p, polished)) {
                                    cand = std::move(polished);
                                }
                                if (accept_if_shorter(p, best_prog, cand)) {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Fallback: Simulate P_wo forward to record regs_at[t], def_at[t] for t = 0..L and splice at latest safe t.
    std::vector<std::array<i64, 64>> regs_at(L + 1);
    std::vector<std::array<uint8_t, 64>> def_at(L + 1);
    regs_at[0].fill(0);
    def_at[0].fill(0);
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        regs_at[0][i] = p.starting_values[i];
        def_at[0][i] = 1;
    }
    for (size_t k = 0; k < L; ++k) {
        regs_at[k + 1] = regs_at[k];
        def_at[k + 1] = def_at[k];
        const Instr& ins = p_wo[k];
        i64 rv = 0;
        if (!def_at[k][ins.i] || !def_at[k][ins.j] ||
            !safe_eval_op(ins.op, regs_at[k][ins.i], regs_at[k][ins.j], p.value_limit, rv)) {
            return false;
        }
        regs_at[k + 1][ins.d] = rv;
        def_at[k + 1][ins.d] = 1;
    }

    // Compute live_across[t] backward for t = 0..L (bitmask of regs read by p_wo[t..L-1] before write)
    std::vector<u64> live_across(L + 1, 0ULL);
    u64 lmask = 0ULL;
    for (size_t rk = L; rk > 0; --rk) {
        size_t k = rk - 1;
        live_across[k + 1] = lmask;
        lmask &= ~(1ULL << p_wo[k].d);
        lmask |= (1ULL << p_wo[k].i);
        lmask |= (1ULL << p_wo[k].j);
    }
    live_across[0] = lmask;

    // Search checkpoints from t = L down to 0 for the latest safe splice point!
    for (size_t rt = L + 1; rt > 0; --rt) {
        const size_t t = rt - 1;
        const auto& rcur = regs_at[t];
        const auto& dcur = def_at[t];
        const u64 la = live_across[t];

        std::array<uint8_t, 64> rmap;
        rmap.fill(INVALID_REG);
        u64 read_mask = 0ULL;
        bool all_present = true;

        for (size_t vi = 0; vi < old_v_regs.size(); ++vi) {
            i64 want_v = old_v_vals[vi];
            // Prefer register already live_across (doesn't consume a dead scratch slot!)
            int found_r = -1;
            for (int r = 0; r < R; ++r) {
                if (dcur[r] && rcur[r] == want_v) {
                    found_r = r;
                    if ((la >> r) & 1ULL) break;
                }
            }
            if (found_r < 0) {
                all_present = false;
                break;
            }
            rmap[old_v_regs[vi]] = static_cast<uint8_t>(found_r);
            read_mask |= (1ULL << found_r);
        }
        if (!all_present) continue;

        const u64 forbidden = la | read_mask;
        uint8_t ns[3] = {INVALID_REG, INVALID_REG, INVALID_REG};
        int nsc = 0;
        for (int r = 0; r < R && nsc < 3; ++r) {
            if (((forbidden >> r) & 1ULL) == 0ULL && !dcur[r]) ns[nsc++] = static_cast<uint8_t>(r);
        }
        for (int r = 0; r < R && nsc < 3; ++r) {
            if (((forbidden >> r) & 1ULL) == 0ULL && dcur[r]) ns[nsc++] = static_cast<uint8_t>(r);
        }
        if (nsc < 3) continue;

        for (int k = 0; k < 3; ++k) rmap[os[k]] = ns[k];

        std::vector<Instr> cand;
        cand.reserve(L + snippet.size());
        cand.insert(cand.end(), p_wo.begin(), p_wo.begin() + static_cast<ptrdiff_t>(t));
        for (const auto& ins : snippet) {
            cand.push_back({ins.op, rmap[ins.i], rmap[ins.j], rmap[ins.d]});
        }
        cand.insert(cand.end(), p_wo.begin() + static_cast<ptrdiff_t>(t), p_wo.end());

        if (cand.size() < best_prog.size() && verify_program(p, cand)) {
            auto polished = run_pass1(p, cand);
            if (polished.size() < cand.size() && verify_program(p, polished)) {
                cand = std::move(polished);
            }
            if (accept_if_shorter(p, best_prog, cand)) {
                return true;
            }
        }
    }
    return false;
}

static bool run_mode1_leaf_batch(const Puzzle& p, std::vector<Instr>& best_prog,
                                 const V3Config& cfg, R3Workspace& ws,
                                 const std::chrono::steady_clock::time_point& t_start,
                                 double mode1_deadline) {
    const int R = p.registers;
    if (R < 4 || R > 64) return false;

    bool overall_improved = false;
    const int max_rounds = std::max(1, cfg.max_rounds);

    auto elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    for (int round = 0; round < max_rounds; ++round) {
        if (elapsed_sec() >= mode1_deadline) break;

        // Pass 1 cleanup before extracting SSA leaves
        {
            auto p1 = run_pass1(p, best_prog);
            if (accept_if_shorter(p, best_prog, p1)) overall_improved = true;
        }

        auto leaves = extract_leaf_targets(p, best_prog);
        if (leaves.empty()) break;

        // Build candidate batch(es):
        //   - On round 0: take all heaviest leaves; if removing all leaves collapses the shared
        //     dictionary (distinct defined values drop sharply), split into a 2-half schedule so
        //     the rich 45-register pool stays alive at t = L_base!
        //   - On round >= 1: also try repacking P_base via allocate_ssa_lazy to expose a richer/different V_snap!
        std::vector<std::vector<LeafTargetInfo>> batches;

        // Measure distinct defined regs at end of full program
        i64 cur_end_regs[64];
        uint8_t cur_end_def[64];
        size_t cur_distinct = 0;
        if (simulate_end_state(p, best_prog, cur_end_regs, cur_end_def)) {
            cur_distinct = count_distinct_defined(R, cur_end_regs, cur_end_def);
        }

        // Check what happens if we remove ALL leaves
        std::vector<i64> all_leaf_vals;
        all_leaf_vals.reserve(leaves.size());
        for (const auto& lf : leaves) all_leaf_vals.push_back(lf.target);
        std::sort(all_leaf_vals.begin(), all_leaf_vals.end());

        auto p_base_all = run_dce_excluding_set(p, best_prog, all_leaf_vals, nullptr);
        i64 base_all_regs[64];
        uint8_t base_all_def[64];
        size_t base_all_distinct = 0;
        if (simulate_end_state(p, p_base_all, base_all_regs, base_all_def)) {
            base_all_distinct = count_distinct_defined(R, base_all_regs, base_all_def);
        }

        const size_t rich_thresh = std::min<size_t>(28, (cur_distinct * 3) / 4);
        if (leaves.size() <= 1 || (round == 0 && base_all_distinct >= rich_thresh)) {
            batches.push_back(leaves);
        } else {
            // Split leaves into 2 complementary batches:
            //  - Round 0 (when removing all leaves collapses seed): keeps shared seed alive!
            //  - Round >= 1: injects half the leaves + their intermediates into V_snap for a fresh R3 pool!
            size_t half = std::max<size_t>(1, leaves.size() / 2);
            std::vector<LeafTargetInfo> b1;
            std::vector<LeafTargetInfo> b2;
            b1.reserve(half);
            b2.reserve(leaves.size() - half);
            for (size_t i = 0; i < half; ++i) b1.push_back(leaves[i]);
            for (size_t i = half; i < leaves.size(); ++i) b2.push_back(leaves[i]);
            batches.push_back(std::move(b1));
            if (!b2.empty()) batches.push_back(std::move(b2));
        }

        bool round_improved = false;

        for (size_t bi = 0; bi < batches.size(); ++bi) {
            if (elapsed_sec() >= mode1_deadline) break;
            const auto& batch = batches[bi];
            if (batch.empty()) continue;

            // Recompute exact excl_cost on current best_prog (may have shrunk in previous batch!)
            std::vector<LeafTargetInfo> active_batch;
            std::vector<i64> B_sorted;
            for (const auto& lf : batch) {
                auto pw = run_dce_excluding_one(p, best_prog, lf.target);
                int ex = static_cast<int>(best_prog.size()) - static_cast<int>(pw.size());
                if (ex >= 6) {
                    active_batch.push_back({lf.target, ex, true});
                    B_sorted.push_back(lf.target);
                }
            }
            if (active_batch.empty()) continue;
            std::sort(B_sorted.begin(), B_sorted.end());

            std::vector<Instr> p_base = run_dce_excluding_set(p, best_prog, B_sorted, nullptr);
            if (!verify_program_excluding_set(p, p_base, B_sorted)) continue;

            // On round >= 1 (or if end state has few distinct values), try lazy-eviction repacking
            // of P_base to maximize distinct values in V_snap at t = L_base (zero extra ops!)
            i64 base_regs[64];
            uint8_t base_def[64];
            if (!simulate_end_state(p, p_base, base_regs, base_def)) continue;
            size_t dist_raw = count_distinct_defined(R, base_regs, base_def);
            if (round >= 1 || dist_raw < static_cast<size_t>(std::min(45, R - 3))) {
                auto repacked = repack_program_diverse_end(p, p_base, B_sorted);
                i64 rp_regs[64];
                uint8_t rp_def[64];
                if (repacked.size() <= p_base.size() &&
                    simulate_end_state(p, repacked, rp_regs, rp_def)) {
                    size_t dist_rp = count_distinct_defined(R, rp_regs, rp_def);
                    if (dist_rp > dist_raw || (round >= 1 && dist_rp >= dist_raw)) {
                        p_base = std::move(repacked);
                        std::memcpy(base_regs, rp_regs, sizeof(base_regs));
                        std::memcpy(base_def, rp_def, sizeof(base_def));
                    }
                }
            }

            i64 max_T = 0;
            for (const auto& lf : active_batch) {
                if (lf.target > max_T) max_T = lf.target;
            }

            // Build S = R3(V_snap) ONCE for the entire batch B!
            auto t_b0 = std::chrono::steady_clock::now();
            R3MitmEngine eng;
            if (!eng.init_from_state(R, p.value_limit, base_regs, base_def, cfg.r3_cap, max_T, ws)) {
                continue;
            }
            double t_build = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_b0).count();
            if (cfg.debug_stats) {
                std::cerr << "[DBG M1] " << p.id << " r=" << round << " b=" << bi
                          << " leaves=" << leaves.size() << " active=" << active_batch.size()
                          << " V=" << eng.pvals.size() << " R1=" << eng.r1_vals.size()
                          << " R2=" << ws.r2.r2_vals.size() << " S=" << ws.S.size()
                          << " build=" << t_build << "s excl=[";
                for (size_t k = 0; k < active_batch.size(); ++k) {
                    if (k) std::cerr << ",";
                    std::cerr << active_batch[k].excl_cost;
                }
                std::cerr << "] S_min=" << (ws.S.empty() ? 0 : ws.S.front())
                          << " S_max=" << (ws.S.empty() ? 0 : ws.S.back()) << "\n";
            }

            // Attack EVERY T_i in active_batch with fair per-target sub-deadline so ALL targets get scanned!
            std::vector<i64> imp_targets;
            std::vector<std::vector<Instr>> imp_ops;
            imp_targets.reserve(active_batch.size());
            imp_ops.reserve(active_batch.size());

            const size_t n_att = active_batch.size();
            for (size_t ti = 0; ti < n_att; ++ti) {
                const auto& lf = active_batch[ti];
                double now_s = elapsed_sec();
                if (now_s >= mode1_deadline) break;
                int budget = lf.excl_cost - 1;
                if (budget < 5) continue;
                double rem_t = mode1_deadline - now_s;
                double per_t_share = rem_t / static_cast<double>(n_att - ti);
                double t_dl = std::min(mode1_deadline, now_s + std::max(0.18, per_t_share * 1.4));
                std::vector<Instr> ops;
                if (eng.search_target_mitm(lf.target, budget, ops, t_dl, &t_start)) {
                    if (static_cast<int>(ops.size()) < lf.excl_cost) {
                        if (cfg.debug_stats) {
                            std::cerr << "  [HIT M1] " << p.id << " T=" << lf.target
                                      << " excl=" << lf.excl_cost << " -> " << ops.size() << "\n";
                        }
                        imp_targets.push_back(lf.target);
                        imp_ops.push_back(std::move(ops));
                    }
                }
            }

            if (imp_targets.empty()) continue;

            // ---------- Safe Commit: Full Batch vs Partial Batch ----------
            if (imp_targets.size() == active_batch.size()) {
                // Case A: ALL targets in active_batch improved!
                std::vector<Instr> cand = p_base;
                for (const auto& ops : imp_ops) {
                    cand.insert(cand.end(), ops.begin(), ops.end());
                }
                if (verify_program(p, cand)) {
                    auto polished = run_pass1(p, cand);
                    if (polished.size() < cand.size() && verify_program(p, polished)) {
                        cand = std::move(polished);
                    }
                    if (accept_if_shorter(p, best_prog, cand)) {
                        round_improved = true;
                        overall_improved = true;
                    }
                }
            } else {
                // Case B: PARTIAL batch improvement (B_imp subset B)!
                // Restore original best_prog, remove ONLY B_imp via DCE -> P' (covers all B \ B_imp!)
                std::vector<i64> B_imp_sorted = imp_targets;
                std::sort(B_imp_sorted.begin(), B_imp_sorted.end());
                std::vector<Instr> p_prime = run_dce_excluding_set(p, best_prog, B_imp_sorted, nullptr);
                if (!verify_program_excluding_set(p, p_prime, B_imp_sorted)) continue;

                i64 end_regs[64];
                uint8_t end_def[64];
                if (!simulate_end_state(p, p_prime, end_regs, end_def)) continue;

                // Option B1: Remap B_imp's new derivations onto P''s end-state registers!
                std::vector<Instr> remapped_all;
                std::vector<uint8_t> ok_mask;
                bool any_remapped = try_remap_batch_onto_end_state(
                    R, p.value_limit, base_regs, eng.scratch_mask,
                    end_regs, end_def, imp_ops, imp_targets, remapped_all, ok_mask);

                size_t ok_cnt = 0;
                for (uint8_t b : ok_mask) ok_cnt += (b ? 1 : 0);

                if (any_remapped && ok_cnt == imp_targets.size()) {
                    std::vector<Instr> cand = p_prime;
                    cand.insert(cand.end(), remapped_all.begin(), remapped_all.end());
                    if (verify_program(p, cand)) {
                        auto polished = run_pass1(p, cand);
                        if (polished.size() < cand.size() && verify_program(p, polished)) {
                            cand = std::move(polished);
                        }
                        if (accept_if_shorter(p, best_prog, cand)) {
                            round_improved = true;
                            overall_improved = true;
                            continue;
                        }
                    }
                }

                // Option B1b: If only a strict subset B_imp_ok remapped cleanly onto P',
                // commit B_imp_ok cleanly onto P'' = DCE(best_prog, B_imp_ok)!
                if (any_remapped && ok_cnt > 0 && ok_cnt < imp_targets.size()) {
                    std::vector<i64> ok_targets;
                    std::vector<std::vector<Instr>> ok_ops;
                    for (size_t k = 0; k < imp_targets.size(); ++k) {
                        if (ok_mask[k]) {
                            ok_targets.push_back(imp_targets[k]);
                            ok_ops.push_back(imp_ops[k]);
                        }
                    }
                    std::vector<i64> ok_sorted = ok_targets;
                    std::sort(ok_sorted.begin(), ok_sorted.end());
                    auto p_sub = run_dce_excluding_set(p, best_prog, ok_sorted, nullptr);
                    i64 sub_regs[64];
                    uint8_t sub_def[64];
                    if (verify_program_excluding_set(p, p_sub, ok_sorted) &&
                        simulate_end_state(p, p_sub, sub_regs, sub_def)) {
                        std::vector<Instr> sub_remapped;
                        std::vector<uint8_t> sub_ok;
                        if (try_remap_batch_onto_end_state(R, p.value_limit, base_regs, eng.scratch_mask,
                                                           sub_regs, sub_def, ok_ops, ok_targets,
                                                           sub_remapped, sub_ok)) {
                            size_t sub_cnt = 0;
                            for (uint8_t b : sub_ok) sub_cnt += (b ? 1 : 0);
                            if (sub_cnt == ok_targets.size()) {
                                std::vector<Instr> cand = p_sub;
                                cand.insert(cand.end(), sub_remapped.begin(), sub_remapped.end());
                                if (verify_program(p, cand)) {
                                    auto polished = run_pass1(p, cand);
                                    if (polished.size() < cand.size() && verify_program(p, polished)) {
                                        cand = std::move(polished);
                                    }
                                    if (accept_if_shorter(p, best_prog, cand)) {
                                        round_improved = true;
                                        overall_improved = true;
                                    }
                                }
                            }
                        }
                    }
                }

                // Option B1c: Timeline-splice any un-remapped improved hits individually at their
                // latest live_across-safe checkpoint inside DCE(best_prog, {T_i})!
                // (Handles the common case where unimproved leaves in B \ B_imp overwrote a V_snap reg!)
                bool any_spliced = false;
                if (ok_cnt < imp_targets.size()) {
                    for (size_t k = 0; k < imp_targets.size(); ++k) {
                        if (ok_mask[k]) continue;
                        if (try_timeline_splice_single_hit(p, best_prog, imp_targets[k], imp_ops[k],
                                                           base_regs, eng.scratch_mask)) {
                            any_spliced = true;
                            round_improved = true;
                            overall_improved = true;
                        }
                    }
                }

                // Option B2: If any target in B_imp still couldn't commit, re-run R3-MITM ONCE on V(len(P'))!
                if (!any_spliced && ok_cnt < imp_targets.size() && elapsed_sec() < mode1_deadline) {
                    // Refresh P' against current best_prog
                    std::vector<i64> rem_imp;
                    std::vector<int> rem_excl;
                    for (size_t k = 0; k < imp_targets.size(); ++k) {
                        auto pw = run_dce_excluding_one(p, best_prog, imp_targets[k]);
                        int ex = static_cast<int>(best_prog.size()) - static_cast<int>(pw.size());
                        if (ex >= 6) {
                            rem_imp.push_back(imp_targets[k]);
                            rem_excl.push_back(ex);
                        }
                    }
                    if (!rem_imp.empty()) {
                        std::vector<i64> rs = rem_imp;
                        std::sort(rs.begin(), rs.end());
                        auto p_end = run_dce_excluding_set(p, best_prog, rs, nullptr);
                        i64 er[64];
                        uint8_t ed[64];
                        if (verify_program_excluding_set(p, p_end, rs) &&
                            simulate_end_state(p, p_end, er, ed)) {
                            i64 mt = 0;
                            for (i64 v : rem_imp) if (v > mt) mt = v;
                            R3MitmEngine eng2;
                            if (eng2.init_from_state(R, p.value_limit, er, ed, cfg.r3_cap, mt, ws)) {
                                std::vector<i64> hit_t;
                                std::vector<std::vector<Instr>> hit_o;
                                for (size_t k = 0; k < rem_imp.size(); ++k) {
                                    if (elapsed_sec() >= mode1_deadline) break;
                                    std::vector<Instr> ops2;
                                    if (eng2.search_target_mitm(rem_imp[k], rem_excl[k] - 1, ops2,
                                                                mode1_deadline, &t_start) &&
                                        static_cast<int>(ops2.size()) < rem_excl[k]) {
                                        hit_t.push_back(rem_imp[k]);
                                        hit_o.push_back(std::move(ops2));
                                    }
                                }
                                if (hit_t.size() == rem_imp.size()) {
                                    std::vector<Instr> cand = p_end;
                                    for (const auto& ops2 : hit_o) {
                                        cand.insert(cand.end(), ops2.begin(), ops2.end());
                                    }
                                    if (verify_program(p, cand)) {
                                        auto polished = run_pass1(p, cand);
                                        if (polished.size() < cand.size() && verify_program(p, polished)) {
                                            cand = std::move(polished);
                                        }
                                        if (accept_if_shorter(p, best_prog, cand)) {
                                            round_improved = true;
                                            overall_improved = true;
                                        }
                                    }
                                } else if (!hit_t.empty()) {
                                    // Commit hit_t subset cleanly via remap onto DCE(best_prog, hit_t)
                                    std::vector<i64> hs = hit_t;
                                    std::sort(hs.begin(), hs.end());
                                    auto p_h = run_dce_excluding_set(p, best_prog, hs, nullptr);
                                    i64 hr[64];
                                    uint8_t hd[64];
                                    if (verify_program_excluding_set(p, p_h, hs) &&
                                        simulate_end_state(p, p_h, hr, hd)) {
                                        std::vector<Instr> h_remapped;
                                        std::vector<uint8_t> h_ok;
                                        if (try_remap_batch_onto_end_state(R, p.value_limit, er,
                                                                           eng2.scratch_mask, hr, hd,
                                                                           hit_o, hit_t, h_remapped,
                                                                           h_ok)) {
                                            size_t hc = 0;
                                            for (uint8_t b : h_ok) hc += (b ? 1 : 0);
                                            if (hc == hit_t.size()) {
                                                std::vector<Instr> cand = p_h;
                                                cand.insert(cand.end(), h_remapped.begin(),
                                                            h_remapped.end());
                                                if (verify_program(p, cand)) {
                                                    auto polished = run_pass1(p, cand);
                                                    if (polished.size() < cand.size() &&
                                                        verify_program(p, polished)) {
                                                        cand = std::move(polished);
                                                    }
                                                    if (accept_if_shorter(p, best_prog, cand)) {
                                                        round_improved = true;
                                                        overall_improved = true;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (!round_improved && round >= 1) break;
    }

    return overall_improved;
}

// ---------- Mode 2: Scale-Engineered Standalone R3-MITM Basin Restart ----------

static bool build_scale_engineered_dictionary(
    const Puzzle& p, int target_K, i64 span_max, uint32_t variant,
    const std::vector<i64>& targets_sorted,
    std::vector<Instr>& out_ops, std::vector<uint8_t>& out_d_regs,
    i64 out_regs[64], uint8_t out_def[64]) {
    const int R = p.registers;
    const int n_sv = static_cast<int>(p.starting_values.size());
    if (R < 4 || R > 64 || n_sv > R - 3) return false;

    out_ops.clear();
    out_d_regs.clear();
    std::memset(out_regs, 0, 64 * sizeof(i64));
    std::memset(out_def, 0, 64 * sizeof(uint8_t));

    std::vector<i64> d_vals;
    std::unordered_set<i64> in_d;
    for (int i = 0; i < n_sv; ++i) {
        out_regs[i] = p.starting_values[i];
        out_def[i] = 1;
        if (in_d.insert(out_regs[i]).second) {
            d_vals.push_back(out_regs[i]);
            out_d_regs.push_back(static_cast<uint8_t>(i));
        }
    }

    // Reserve scratch registers R-3, R-2, R-1; dictionary uses 0 .. R-4
    const int max_d_reg = R - 3;
    int next_reg = n_sv;

    // Ensure 1 is in dictionary if missing and space permits
    if (in_d.find(1LL) == in_d.end() && next_reg < max_d_reg && n_sv > 0) {
        out_ops.push_back({OP_DIV, 0, 0, static_cast<uint8_t>(next_reg)});
        out_regs[next_reg] = 1;
        out_def[next_reg] = 1;
        in_d.insert(1LL);
        d_vals.push_back(1);
        out_d_regs.push_back(static_cast<uint8_t>(next_reg));
        ++next_reg;
    }

    const int eff_K = std::min(target_K, max_d_reg);
    const i128 vl128 = static_cast<i128>(p.value_limit);
    const double log_max = std::log2(static_cast<double>(std::max<i64>(4, span_max)));

    // Precompute logarithmic scale targets spanning [1 .. span_max]
    const int n_to_add = std::max(0, eff_K - static_cast<int>(d_vals.size()));
    std::vector<double> goal_logs;
    goal_logs.reserve(static_cast<size_t>(n_to_add));
    for (int s = 0; s < n_to_add; ++s) {
        double frac = (static_cast<double>(s) + (variant == 0 ? 0.5 : 0.7)) /
                      static_cast<double>(std::max(1, n_to_add));
        // Slightly denser in low-mid scales (pow 1.15)
        double g = 1.5 + (log_max - 1.5) * std::pow(frac, variant == 0 ? 1.10 : 1.25);
        goal_logs.push_back(g);
    }

    for (int step = 0; step < n_to_add && next_reg < max_d_reg; ++step) {
        const double goal_log = goal_logs[static_cast<size_t>(step)];
        const size_t cur_k = d_vals.size();

        bool found = false;
        double best_score = -1e18;
        i64 best_val = 0;
        Instr best_ins{};

        auto eval_cand = [&](i64 val, uint8_t op, uint8_t ra, uint8_t rb) {
            if (val < 2 || val > p.value_limit) return;
            if (in_d.find(val) != in_d.end()) return;

            double lv = std::log2(static_cast<double>(val));
            double dist = std::fabs(lv - goal_log);
            double sc = -dist * 120.0;

            // Strong anti-collision bonuses: odd & coprime to 3, 5, 7 maximize |R1| and |R2|!
            if ((val & 1LL) == 1LL) sc += 320.0;
            if ((val % 3) != 0) sc += 120.0;
            if ((val % 5) != 0) sc += 65.0;
            if ((val % 7) != 0) sc += 40.0;
            if ((val % 11) != 0) sc += 20.0;

            // Penalize small multiples / close collisions with existing dictionary entries
            for (i64 dv : d_vals) {
                if (dv >= 2 && (val == dv * 2 || val == dv * 3 || val == dv * 4)) {
                    sc -= 420.0;
                }
                i64 diff = (val > dv) ? (val - dv) : (dv - val);
                if (diff <= 2 && val > 32) sc -= 180.0;
            }

            // Target bonus
            if (std::binary_search(targets_sorted.begin(), targets_sorted.end(), val)) {
                sc += 50000.0;
            }

            // Deterministic variant tie-breaker for genuine diversity between K=38 and K=44
            u64 h = splitmix64(static_cast<u64>(val) ^ (static_cast<u64>(variant + 1) * 0x9e3779b97f4a7c15ULL));
            sc += static_cast<double>(h & 1023ULL) * 0.02;

            if (!found || sc > best_score) {
                found = true;
                best_score = sc;
                best_val = val;
                best_ins = {op, ra, rb, static_cast<uint8_t>(next_reg)};
            }
        };

        for (size_t i = 0; i < cur_k; ++i) {
            const i64 a = d_vals[i];
            const uint8_t ra = out_d_regs[i];
            for (size_t j = i; j < cur_k; ++j) {
                const i64 b = d_vals[j];
                const uint8_t rb = out_d_regs[j];
                i128 s = static_cast<i128>(a) + b;
                if (s <= vl128) eval_cand(static_cast<i64>(s), OP_ADD, ra, rb);
                i128 pr = static_cast<i128>(a) * b;
                if (pr <= vl128) eval_cand(static_cast<i64>(pr), OP_MUL, ra, rb);
                if (a > b) {
                    eval_cand(a - b, OP_SUB, ra, rb);
                    if (b >= 2 && (a % b) == 0) eval_cand(a / b, OP_DIV, ra, rb);
                } else if (b > a) {
                    eval_cand(b - a, OP_SUB, rb, ra);
                    if (a >= 2 && (b % a) == 0) eval_cand(b / a, OP_DIV, rb, ra);
                }
            }
        }

        if (!found) break;
        out_ops.push_back(best_ins);
        out_regs[next_reg] = best_val;
        out_def[next_reg] = 1;
        in_d.insert(best_val);
        d_vals.push_back(best_val);
        out_d_regs.push_back(static_cast<uint8_t>(next_reg));
        ++next_reg;
    }

    return !d_vals.empty();
}

static bool run_mode2_basin_restart(const Puzzle& p, std::vector<Instr>& best_prog,
                                    const V3Config& cfg, R3Workspace& ws,
                                    const std::chrono::steady_clock::time_point& t_start,
                                    double deadline_sec) {
    const int R = p.registers;
    if (R < 5 || R > 64) return false;
    if (static_cast<int>(best_prog.size()) < cfg.mode2_min_len) return false;

    std::vector<i64> sv_sorted = p.starting_values;
    std::sort(sv_sorted.begin(), sv_sorted.end());
    std::vector<i64> targets_sorted;
    for (i64 t : p.targets) {
        if (!std::binary_search(sv_sorted.begin(), sv_sorted.end(), t)) targets_sorted.push_back(t);
    }
    std::sort(targets_sorted.begin(), targets_sorted.end());
    targets_sorted.erase(std::unique(targets_sorted.begin(), targets_sorted.end()), targets_sorted.end());
    if (targets_sorted.empty()) return false;

    const i64 max_T = targets_sorted.back();
    const i64 sq_vl = exact_isqrt(p.value_limit);
    const i64 sq_mt = exact_isqrt(max_T);
    const i64 span_vl = static_cast<i64>(
        std::min<i128>(static_cast<i128>(p.value_limit),
                       std::max<i128>(1000000LL, static_cast<i128>(sq_vl) * 4)));
    const i64 span_mt = static_cast<i64>(
        std::min<i128>(static_cast<i128>(p.value_limit),
                       std::max<i128>(1000000LL, static_cast<i128>(sq_mt) * 4)));

    struct RestartCfg {
        int K;
        i64 span;
        uint32_t variant;
    };
    const std::array<RestartCfg, 2> restarts = {{
        {std::min(38, R - 3), span_mt, 0},
        {std::min(44, R - 3), span_vl, 1},
    }};

    auto elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    bool improved = false;
    const uint8_t scratch[3] = {
        static_cast<uint8_t>(R - 3),
        static_cast<uint8_t>(R - 2),
        static_cast<uint8_t>(R - 1),
    };
    const u64 scratch_mask = (1ULL << scratch[0]) | (1ULL << scratch[1]) | (1ULL << scratch[2]);

    for (const auto& rc : restarts) {
        if (elapsed_sec() >= deadline_sec) break;

        std::vector<Instr> init_ops;
        std::vector<uint8_t> d_regs;
        i64 d_state_regs[64];
        uint8_t d_state_def[64];
        if (!build_scale_engineered_dictionary(p, rc.K, rc.span, rc.variant, targets_sorted,
                                               init_ops, d_regs, d_state_regs, d_state_def)) {
            continue;
        }

        // Build S = R3(D) ONCE!
        R3MitmEngine eng;
        if (!eng.init_from_state(R, p.value_limit, d_state_regs, d_state_def, cfg.r3_cap, max_T, ws,
                                 true, &d_regs, scratch)) {
            continue;
        }

        // Free target-cache registers outside D and {s0, s1, s2} for direct target-to-target links!
        u64 d_mask = scratch_mask;
        for (uint8_t r : d_regs) d_mask |= (1ULL << r);
        std::vector<uint8_t> cache_regs;
        for (int r = 0; r < R; ++r) {
            if (((d_mask >> r) & 1ULL) == 0ULL) cache_regs.push_back(static_cast<uint8_t>(r));
        }

        std::vector<Instr> prog = init_ops;
        i64 sim_regs[64];
        uint8_t sim_def[64];
        std::memcpy(sim_regs, d_state_regs, sizeof(sim_regs));
        std::memcpy(sim_def, d_state_def, sizeof(sim_def));

        std::unordered_set<i64> covered;
        for (int r = 0; r < R; ++r) {
            if (sim_def[r]) covered.insert(sim_regs[r]);
        }

        std::vector<std::pair<i64, uint8_t>> cached_targets;  // (val, reg)
        size_t next_cache_slot = 0;
        bool aborted = false;

        // Helper: try direct link from any cached target P in 1..4 ops (P +- d, q*P +- d, P/d +- r)
        auto try_direct_target_link = [&](i64 T, int max_b, std::vector<Instr>& out_ops) -> bool {
            if (cached_targets.empty() || max_b <= 0) return false;
            out_ops.clear();
            int best_c = max_b + 1;
            const i128 vl128 = static_cast<i128>(p.value_limit);

            auto consider = [&](std::vector<Instr>& seq) {
                if (static_cast<int>(seq.size()) >= best_c) return;
                if (verify_scratch_snippet(sim_regs, sim_def, R, p.value_limit, scratch_mask, seq, T)) {
                    best_c = static_cast<int>(seq.size());
                    out_ops = std::move(seq);
                }
            };

            for (const auto& ct : cached_targets) {
                const i64 P = ct.first;
                const uint8_t rp = ct.second;
                // 1. Additive / subtractive shift: T = P +- d (d in V, R1, R2, R3)
                i64 diff = (T > P) ? (T - P) : (P - T);
                if (diff > 0 && eng.in_S(static_cast<u64>(diff))) {
                    std::vector<Instr> seq;
                    uint8_t rd = eng.reconstruct_le_3(static_cast<u64>(diff), scratch[0], scratch[1], seq);
                    if (rd != INVALID_REG) {
                        if (T > P) seq.push_back({OP_ADD, rp, rd, scratch[0]});
                        else seq.push_back({OP_SUB, rp, rd, scratch[0]});
                        consider(seq);
                    }
                }
                // 2. Multiplicative: T = q * P +- r (q in V U R1, r in V U R1 U R2)
                if (P >= 2 && T >= P) {
                    i64 q = T / P;
                    i64 rem = T - q * P;
                    for (int dq = 0; dq <= 1; ++dq) {
                        i64 qc = q + dq;
                        if (qc < 2 || static_cast<i128>(qc) * P > vl128) continue;
                        if (!eng.in_v_or_r1(static_cast<u64>(qc))) continue;
                        i64 r = (dq == 0) ? rem : (qc * P - T);
                        std::vector<Instr> seq;
                        uint8_t rq = eng.reconstruct_le_3(static_cast<u64>(qc), scratch[0], scratch[1], seq);
                        if (rq == INVALID_REG) continue;
                        seq.push_back({OP_MUL, rp, rq, scratch[0]});
                        if (r == 0) {
                            consider(seq);
                        } else if (eng.in_S(static_cast<u64>(r))) {
                            uint8_t rr = eng.reconstruct_le_3(static_cast<u64>(r), scratch[1], scratch[2], seq);
                            if (rr != INVALID_REG) {
                                seq.push_back({(dq == 0) ? OP_ADD : OP_SUB, scratch[0], rr, scratch[0]});
                                consider(seq);
                            }
                        }
                    }
                }
                // 3. Exact divisor: T = P / d +- r
                if (P > T && T >= 2) {
                    i64 d = P / T;
                    for (i64 dc = std::max<i64>(2, d); dc <= d + 1; ++dc) {
                        if ((P % dc) != 0) continue;
                        if (!eng.in_v_or_r1(static_cast<u64>(dc))) continue;
                        i64 base = P / dc;
                        i64 r = (T > base) ? (T - base) : (base - T);
                        std::vector<Instr> seq;
                        uint8_t rd = eng.reconstruct_le_3(static_cast<u64>(dc), scratch[0], scratch[1], seq);
                        if (rd == INVALID_REG) continue;
                        seq.push_back({OP_DIV, rp, rd, scratch[0]});
                        if (r == 0) {
                            consider(seq);
                        } else if (eng.in_S(static_cast<u64>(r))) {
                            uint8_t rr = eng.reconstruct_le_3(static_cast<u64>(r), scratch[1], scratch[2], seq);
                            if (rr != INVALID_REG) {
                                seq.push_back({(T > base) ? OP_ADD : OP_SUB, scratch[0], rr, scratch[0]});
                                consider(seq);
                            }
                        }
                    }
                }
            }
            return !out_ops.empty();
        };

        // Solve targets in ascending order (groups nearby targets for direct target-to-target links!)
        const size_t NT = targets_sorted.size();
        for (size_t ti = 0; ti < NT; ++ti) {
            if (elapsed_sec() >= deadline_sec) {
                aborted = true;
                break;
            }
            const i64 T = targets_sorted[ti];
            if (covered.find(T) != covered.end()) continue;

            const size_t rem_uncov = NT - ti - 1;
            if (prog.size() + rem_uncov >= best_prog.size() + 8) {
                aborted = true;
                break;
            }

            std::vector<Instr> ops;
            int cur_best = INF_COST;

            // 1. Direct target-to-target link
            {
                std::vector<Instr> link_ops;
                if (try_direct_target_link(T, 8, link_ops)) {
                    cur_best = static_cast<int>(link_ops.size());
                    ops = std::move(link_ops);
                }
            }

            // 2. R3 Two-Pointer MITM (0..9 ops)
            if (cur_best > 1) {
                std::vector<Instr> mitm_ops;
                int mitm_b = std::min(9, cur_best - 1);
                if (eng.search_target_mitm(T, mitm_b, mitm_ops, deadline_sec, &t_start)) {
                    if (static_cast<int>(mitm_ops.size()) < cur_best) {
                        cur_best = static_cast<int>(mitm_ops.size());
                        ops = std::move(mitm_ops);
                    }
                }
            }

            // 3. Fast backward beam fallback (beam_w = cfg.beam_w) if MITM did not hit <= 9
            if (ops.empty()) {
                int max_rem_budget = std::min(
                    18, static_cast<int>(best_prog.size() + 8 - prog.size() - rem_uncov));
                if (max_rem_budget >= 4) {
                    eng.search_backward_beam_fallback(T, max_rem_budget, cfg.beam_w, ops,
                                                      deadline_sec, &t_start);
                }
            }

            // 4. Guaranteed binary fallback if beam also didn't hit
            if (ops.empty()) {
                if (!eng.build_binary_into_s0(T, ops)) {
                    aborted = true;
                    break;
                }
            }

            // Optionally redirect final instruction's destination to a free cache register (never touching D!)
            if (!ops.empty() && !cache_regs.empty()) {
                uint8_t cache_r = cache_regs[next_cache_slot % cache_regs.size()];
                // Only redirect if final op produces T and doesn't touch D
                std::vector<Instr> test_ops = ops;
                test_ops.back().d = cache_r;
                i64 tr[64];
                uint8_t td[64];
                std::memcpy(tr, sim_regs, sizeof(tr));
                std::memcpy(td, sim_def, sizeof(td));
                bool ok = true;
                for (const auto& ins : test_ops) {
                    if (!td[ins.i] || !td[ins.j]) { ok = false; break; }
                    i64 rv = 0;
                    if (!safe_eval_op(ins.op, tr[ins.i], tr[ins.j], p.value_limit, rv)) { ok = false; break; }
                    tr[ins.d] = rv;
                    td[ins.d] = 1;
                }
                if (ok && tr[cache_r] == T) {
                    ops = std::move(test_ops);
                    // Update cached_targets entry for cache_r
                    bool replaced = false;
                    for (auto& ct : cached_targets) {
                        if (ct.second == cache_r) {
                            ct.first = T;
                            replaced = true;
                            break;
                        }
                    }
                    if (!replaced) cached_targets.push_back({T, cache_r});
                    ++next_cache_slot;
                }
            }

            // Commit ops into prog and advance sim_regs
            for (const auto& ins : ops) {
                i64 rv = 0;
                if (!safe_eval_op(ins.op, sim_regs[ins.i], sim_regs[ins.j], p.value_limit, rv)) {
                    aborted = true;
                    break;
                }
                sim_regs[ins.d] = rv;
                sim_def[ins.d] = 1;
                covered.insert(rv);
                prog.push_back(ins);
            }
            if (aborted) break;
        }

        if (!aborted && verify_program(p, prog)) {
            auto polished = run_pass1(p, prog);
            if (polished.size() < prog.size() && verify_program(p, polished)) {
                prog = std::move(polished);
            }
            if (accept_if_shorter(p, best_prog, prog)) {
                improved = true;
            }
        }
    }

    return improved;
}

// ---------- Top-Level LNS v3 Optimizer Per Puzzle ----------

static std::vector<Instr> optimize_puzzle_v3(const Puzzle& p, const std::vector<Instr>& orig_prog,
                                             const V3Config& cfg) {
    if (!verify_program(p, orig_prog)) return orig_prog;

    const auto t_start = std::chrono::steady_clock::now();
    R3Workspace& ws = get_thread_workspace(cfg.r3_cap);

    // Optional isolated MITM-only mode (for unit testing exact R3-MITM reconstruction directly on starting_values)
    if (cfg.mitm_only) {
        i64 sv_regs[64];
        uint8_t sv_def[64];
        std::memset(sv_regs, 0, sizeof(sv_regs));
        std::memset(sv_def, 0, sizeof(sv_def));
        for (size_t i = 0; i < p.starting_values.size() && i < 64; ++i) {
            sv_regs[i] = p.starting_values[i];
            sv_def[i] = 1;
        }
        i64 max_T = 0;
        for (i64 t : p.targets) if (t > max_T) max_T = t;
        R3MitmEngine eng;
        if (eng.init_from_state(p.registers, p.value_limit, sv_regs, sv_def, cfg.r3_cap, max_T, ws)) {
            std::vector<Instr> cand;
            bool ok = true;
            std::vector<i64> uniq_t = p.targets;
            std::sort(uniq_t.begin(), uniq_t.end());
            uniq_t.erase(std::unique(uniq_t.begin(), uniq_t.end()), uniq_t.end());
            for (i64 T : uniq_t) {
                std::vector<Instr> ops;
                if (!eng.search_target_mitm(T, 9, ops, cfg.time_per_puzzle, &t_start)) {
                    ok = false;
                    break;
                }
                cand.insert(cand.end(), ops.begin(), ops.end());
            }
            if (ok && cand.size() < orig_prog.size() && verify_program(p, cand)) {
                return cand;
            }
        }
        return orig_prog;
    }

    std::vector<Instr> best_prog = orig_prog;

    // Initial Pass 1 polish (SSA CSE + DCE + Peephole)
    {
        auto p1 = run_pass1(p, best_prog);
        accept_if_shorter(p, best_prog, p1);
    }

    const bool will_run_mode2 =
        cfg.enable_mode2 && static_cast<int>(best_prog.size()) >= cfg.mode2_min_len;
    const double mode1_deadline =
        will_run_mode2 ? (cfg.time_per_puzzle * 0.65) : cfg.time_per_puzzle;

    // Mode 1: Zero-Setup SSA Leaf-Batch LNS (Multi-Round)
    if (cfg.enable_mode1) {
        run_mode1_leaf_batch(p, best_prog, cfg, ws, t_start, mode1_deadline);
    }

    // Mode 2: Scale-Engineered Standalone R3-MITM Basin Restart (for Heavy Puzzles cur_len >= 100)
    if (cfg.enable_mode2 && static_cast<int>(best_prog.size()) >= cfg.mode2_min_len) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (el < cfg.time_per_puzzle) {
            run_mode2_basin_restart(p, best_prog, cfg, ws, t_start, cfg.time_per_puzzle);
        }
    }

    // Final Pass 1 polish & strict monotonicity guarantee
    {
        auto final_p1 = run_pass1(p, best_prog);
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

    V3Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--rounds" && i + 1 < argc) {
            cfg.max_rounds = std::max(0, std::atoi(argv[++i]));
        } else if (arg == "--time-per-puzzle" && i + 1 < argc) {
            cfg.time_per_puzzle = std::max(0.05, std::atof(argv[++i]));
        } else if (arg == "--r3-cap" && i + 1 < argc) {
            cfg.r3_cap = static_cast<size_t>(
                std::max<unsigned long long>(4096ULL, std::strtoull(argv[++i], nullptr, 10)));
        } else if (arg == "--beam-w" && i + 1 < argc) {
            cfg.beam_w = std::max(16, std::atoi(argv[++i]));
        } else if (arg == "--threads" && i + 1 < argc) {
            cfg.threads = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--mode2-min-len" && i + 1 < argc) {
            cfg.mode2_min_len = std::max(0, std::atoi(argv[++i]));
        } else if (arg == "--seed" && i + 1 < argc) {
            cfg.seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--no-mode1") {
            cfg.enable_mode1 = false;
        } else if (arg == "--no-mode2") {
            cfg.enable_mode2 = false;
        } else if (arg == "--mitm-only") {
            cfg.mitm_only = true;
        } else if (arg == "--debug-stats") {
            cfg.debug_stats = true;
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
    // Cap active OpenMP threads so peak RAM stays safely < 1.5 GB!
    // Per thread: S (r3_cap*8B) + radix_tmp (r3_cap*8B) + R2Table (~20MB)
    const size_t per_thread_bytes = cfg.r3_cap * 16ULL + 24ULL * 1024ULL * 1024ULL;
    const int ram_safe_threads =
        std::max(1, static_cast<int>((1400ULL * 1024ULL * 1024ULL) / std::max<size_t>(1, per_thread_bytes)));
    int active_threads = std::min({omp_get_max_threads(), 8, ram_safe_threads});
    if (cfg.threads > 0) active_threads = std::min(cfg.threads, active_threads);
    if (N < static_cast<size_t>(active_threads)) active_threads = std::max(1, static_cast<int>(N));
    omp_set_num_threads(active_threads);
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int64_t idx = 0; idx < static_cast<int64_t>(N); ++idx) {
        const auto& t = tasks[static_cast<size_t>(idx)];
        results[static_cast<size_t>(idx)] = optimize_puzzle_v3(t.puzzle, t.program, cfg);
    }

    for (size_t idx = 0; idx < N; ++idx) {
        std::string out = serialize_result_line(tasks[idx].puzzle.id, results[idx]);
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    std::cout.flush();
    return 0;
}
