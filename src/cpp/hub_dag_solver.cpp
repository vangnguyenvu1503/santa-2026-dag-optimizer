// OpenMP-parallel C++17 Joint Multi-Target Backward Hub-Harvesting Solver
// for Santa 2026 (Solver #6: cpp_hub_dag).
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/hub_dag_solver.cpp -o bin/hub_dag_solver.exe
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

static bool g_debug_stats = false;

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

static inline int bitlen64(i64 x) {
    if (x <= 0) return 0;
    return 64 - __builtin_clzll(static_cast<u64>(x));
}

static inline size_t next_pow2(size_t n) {
    size_t p = 16;
    while (p < n) p <<= 1;
    return p;
}

// Fast 64-bit unsigned division/modulo for positive x < 2^62 and m >= 2 using __uint128_t.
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

// Open-addressing hash map for positive int64 keys (0 = empty).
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

// Generation-stamped hash set for O(1) clear between searches.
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

// Epoch-stamped 524,288-slot flat open-addressed R2 hash table (capped at 262,144 unique entries)
// paired with a 256 KB L2-resident blocked Bloom filter for O(1) clear and fast negative lookup.
struct R2Table {
    static constexpr size_t CAP = 524288;         // 2^19 slots * 16B = 8 MB
    static constexpr size_t MASK = CAP - 1;
    static constexpr size_t MAX_ENTRIES = 262144; // <= 50% load factor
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

// Fast epoch-stamped flat hash map for cross-target ancestor collisions:
//   x -> linked list of (target_i, bwd_cost, node_idx).
// Tracks slots with >= 2 target hits directly in `shared_slots` so scoring is O(|shared|).
struct HubCollisionTable {
    static constexpr size_t CAP = 262144; // 2^18 slots
    static constexpr size_t MASK = CAP - 1;
    static constexpr uint32_t NULL_EDGE = 0xFFFFFFFFU;

    struct Slot {
        i64 key;
        uint32_t epoch;
        uint32_t head;
        uint16_t count;
        int16_t self_ti; // >= 0 if key == uncovered_sorted[self_ti], else -1
    };

    struct Edge {
        uint32_t next;
        int32_t nid;
        uint8_t ti;
        uint8_t bwd_cost;
        uint16_t pad;
    };

    std::vector<Slot> slots;
    std::vector<Edge> edges;
    std::vector<uint32_t> shared_slots;
    uint32_t cur_epoch = 1;
    size_t unique_keys = 0;

    void ensure_init() {
        if (slots.empty()) {
            slots.resize(CAP);
            std::memset(slots.data(), 0, CAP * sizeof(Slot));
            edges.reserve(81920);
            shared_slots.reserve(8192);
            cur_epoch = 1;
            unique_keys = 0;
        }
    }

    void clear() {
        ensure_init();
        ++cur_epoch;
        if (cur_epoch == 0) {
            std::memset(slots.data(), 0, CAP * sizeof(Slot));
            cur_epoch = 1;
        }
        edges.clear();
        shared_slots.clear();
        unique_keys = 0;
    }

    inline void add_hit(i64 x, uint8_t ti, uint8_t bwd_cost, int32_t nid, bool is_self_target) {
        auto update_or_append = [&](size_t idx) {
            Slot& s = slots[idx];
            if (is_self_target) s.self_ti = static_cast<int16_t>(ti);
            for (uint32_t ei = s.head; ei != NULL_EDGE; ei = edges[ei].next) {
                if (edges[ei].ti == ti) {
                    if (bwd_cost < edges[ei].bwd_cost) {
                        edges[ei].bwd_cost = bwd_cost;
                        edges[ei].nid = nid;
                    }
                    return;
                }
            }
            uint32_t eidx = static_cast<uint32_t>(edges.size());
            edges.push_back({s.head, nid, ti, bwd_cost, 0});
            s.head = eidx;
            ++s.count;
            if (s.count == 2) shared_slots.push_back(static_cast<uint32_t>(idx));
        };

        if (unique_keys >= (CAP / 2) - 64) {
            size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(x))) & MASK;
            while (slots[idx].epoch == cur_epoch) {
                if (slots[idx].key == x) {
                    update_or_append(idx);
                    return;
                }
                idx = (idx + 1) & MASK;
            }
            return;
        }

        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(x))) & MASK;
        while (true) {
            Slot& s = slots[idx];
            if (s.epoch != cur_epoch) {
                uint32_t eidx = static_cast<uint32_t>(edges.size());
                edges.push_back({NULL_EDGE, nid, ti, bwd_cost, 0});
                s.key = x;
                s.epoch = cur_epoch;
                s.head = eidx;
                s.count = 1;
                s.self_ti = is_self_target ? static_cast<int16_t>(ti) : -1;
                ++unique_keys;
                return;
            }
            if (s.key == x) {
                update_or_append(idx);
                return;
            }
            idx = (idx + 1) & MASK;
        }
    }
};

static HubCollisionTable& get_thread_hub_table() {
    static thread_local HubCollisionTable tbl;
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

// Exact BFS over value-set bitmasks for tiny puzzles (value_limit <= 32, <= 8 uncovered targets).
static std::vector<Instr> solve_tiny_bfs_32(const Puzzle& p, const std::vector<i64>& uncovered) {
    const int vl = static_cast<int>(p.value_limit);
    const int n_sv = static_cast<int>(p.starting_values.size());
    if (vl <= 0 || vl > 32 || uncovered.empty() || uncovered.size() > 8) return {};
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

// Exact bounded BFS for small puzzles (max_target <= 256, n_targets <= 8, up to depth 6).
static std::vector<Instr> solve_tiny_bfs_256(const Puzzle& p, const std::vector<i64>& uncovered) {
    if (uncovered.empty() || uncovered.size() > 8 || uncovered.back() > 256) return {};
    const int n_sv = static_cast<int>(p.starting_values.size());
    if (n_sv > 8 || p.registers < n_sv + 7) return {};
    const int cap_v = static_cast<int>(std::min<i64>(p.value_limit, 256LL));

    struct State256 {
        uint16_t vals[16];
        uint8_t n = 0;
        uint8_t cov_mask = 0;
        int32_t parent = -1;
        uint8_t op = 0;
        uint16_t va = 0;
        uint16_t vb = 0;
        uint16_t vd = 0;
        uint8_t depth = 0;
    };

    auto hash_state = [](const uint16_t* vals, uint8_t n) -> u64 {
        u64 h = splitmix64(n);
        for (uint8_t i = 0; i < n; ++i) {
            h = splitmix64(h ^ (static_cast<u64>(vals[i]) * 0x9e3779b97f4a7c15ULL + i));
        }
        return h;
    };

    uint16_t targets[8];
    const uint8_t nt = static_cast<uint8_t>(uncovered.size());
    for (uint8_t i = 0; i < nt; ++i) targets[i] = static_cast<uint16_t>(uncovered[i]);
    const uint8_t full_mask = static_cast<uint8_t>((1U << nt) - 1U);

    State256 root;
    std::unordered_map<uint16_t, int> sv_reg_map;
    for (int i = 0; i < n_sv; ++i) {
        i64 v = p.starting_values[i];
        if (v >= 1 && v <= cap_v) {
            uint16_t uv = static_cast<uint16_t>(v);
            if (sv_reg_map.find(uv) == sv_reg_map.end()) {
                sv_reg_map[uv] = i;
                if (root.n < 16) root.vals[root.n++] = uv;
            }
        }
    }
    if (root.n == 0) return {};
    std::sort(root.vals, root.vals + root.n);

    static constexpr size_t MAX_STATES = 40000;
    static constexpr int MAX_DEPTH = 6;

    std::vector<State256> q;
    q.reserve(8192);
    q.push_back(root);

    std::unordered_map<u64, uint8_t> visited;
    visited.reserve(16384);
    visited[hash_state(root.vals, root.n)] = 1;

    int32_t goal_idx = -1;
    for (size_t head = 0; head < q.size() && goal_idx < 0; ++head) {
        const State256 cur = q[head];
        if (cur.depth >= MAX_DEPTH || cur.n >= 16) continue;
        // Prune if remaining depth cannot possibly cover remaining uncovered targets.
        int rem_t = __builtin_popcount(static_cast<unsigned>(full_mask ^ cur.cov_mask));
        if (cur.depth + rem_t > MAX_DEPTH) continue;

        auto try_add = [&](uint8_t op, uint16_t a, uint16_t b, int res) -> bool {
            if (res < 1 || res > cap_v) return false;
            uint16_t uv = static_cast<uint16_t>(res);
            for (uint8_t k = 0; k < cur.n; ++k) {
                if (cur.vals[k] == uv) return false;
            }
            State256 nxt;
            nxt.n = static_cast<uint8_t>(cur.n + 1);
            uint8_t pos = 0;
            while (pos < cur.n && cur.vals[pos] < uv) {
                nxt.vals[pos] = cur.vals[pos];
                ++pos;
            }
            nxt.vals[pos] = uv;
            for (uint8_t k = pos; k < cur.n; ++k) nxt.vals[k + 1] = cur.vals[k];

            uint8_t nmask = cur.cov_mask;
            for (uint8_t t = 0; t < nt; ++t) {
                if (targets[t] == uv) nmask |= static_cast<uint8_t>(1U << t);
            }
            nxt.cov_mask = nmask;
            nxt.parent = static_cast<int32_t>(head);
            nxt.op = op;
            nxt.va = a;
            nxt.vb = b;
            nxt.vd = uv;
            nxt.depth = static_cast<uint8_t>(cur.depth + 1);

            if (nmask == full_mask) {
                goal_idx = static_cast<int32_t>(q.size());
                q.push_back(nxt);
                return true;
            }
            int nrem = __builtin_popcount(static_cast<unsigned>(full_mask ^ nmask));
            if (nxt.depth + nrem > MAX_DEPTH) return false;
            if (q.size() >= MAX_STATES) return false;
            u64 h = hash_state(nxt.vals, nxt.n);
            if (visited.emplace(h, 1).second) {
                q.push_back(nxt);
            }
            return false;
        };

        for (uint8_t i = 0; i < cur.n && goal_idx < 0; ++i) {
            uint16_t a = cur.vals[i];
            for (uint8_t j = i; j < cur.n && goal_idx < 0; ++j) {
                uint16_t b = cur.vals[j];
                if (static_cast<int>(a) + b <= cap_v && try_add(OP_ADD, a, b, static_cast<int>(a) + b)) break;
                if (static_cast<int>(a) * b <= cap_v && try_add(OP_MUL, a, b, static_cast<int>(a) * b)) break;
                if (b > a && try_add(OP_SUB, b, a, static_cast<int>(b) - a)) break;
                if (a > 0 && (b % a) == 0 && try_add(OP_DIV, b, a, b / a)) break;
            }
        }
    }

    if (goal_idx < 0) return {};

    std::vector<int32_t> path;
    for (int32_t cur = goal_idx; cur > 0; cur = q[cur].parent) {
        path.push_back(cur);
    }
    std::reverse(path.begin(), path.end());

    std::unordered_map<uint16_t, int> reg_of_val = sv_reg_map;
    int next_reg = n_sv;
    std::vector<Instr> prog;
    prog.reserve(path.size());
    for (int32_t idx : path) {
        const State256& nd = q[idx];
        auto ia = reg_of_val.find(nd.va);
        auto ib = reg_of_val.find(nd.vb);
        if (ia == reg_of_val.end() || ib == reg_of_val.end() || next_reg >= p.registers) return {};
        int rd = next_reg++;
        prog.push_back({nd.op, static_cast<uint8_t>(ia->second), static_cast<uint8_t>(ib->second),
                        static_cast<uint8_t>(rd)});
        reg_of_val[nd.vd] = rd;
    }
    return prog;
}

// ---------- Pool Tables & Step Definitions (45-Pool + 3-Scratch: s0, s1, s2) ----------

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

// Per-multiplier bitmask residue table (128 slots per multiplier; |V| <= 45 < 64).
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

// Compact hash table for 3-op steps: (m_slot, rem) -> up to 2 best three_r1 indices.
struct ThreeOpTable {
    struct Slot {
        i64 rem;
        uint16_t idx0;
        uint16_t idx1;
        uint8_t m_slot;  // 0xFF = empty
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
            idx = (idx + 1) & MASK_OR(mask);
        }
    }

    static inline size_t MASK_OR(size_t m) { return m; }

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
    STEP_DIV_M,         // 1 op: s0 = src * m_reg
    STEP_MUL_D,         // 1 op: s0 = src / d_reg
    STEP_SQRT,          // 1 op: s0 = src * src
    STEP_HALF,          // 1 op: s0 = src + src
    STEP_SUB_R,         // 1 op: s0 = src + r_reg
    STEP_ADD_R,         // 1 op: s0 = src - r_reg
    STEP_RSUB,          // 1 op: s0 = r_reg - src
    STEP_2OP_PLUS,      // 2 ops: s0 = src * m_reg; s0 = s0 + r_reg
    STEP_2OP_MINUS,     // 2 ops: s0 = src * m_reg; s0 = s0 - r_reg
    STEP_3OP_PLUS,      // 3 ops: s1 = three_r1[aux]; s0 = src * m_reg; s0 = s0 + s1
    STEP_3OP_MINUS,     // 3 ops: s1 = three_r1[aux]; s0 = src * m_reg; s0 = s0 - s1
    STEP_R1M_EXACT,     // 2 ops: s1 = R1[m_idx]; s0 = src * s1
    STEP_R1M_V_PLUS,    // 3 ops: s1 = R1[m_idx]; s0 = src * s1; s0 = s0 + aux_reg
    STEP_R1M_V_MINUS,   // 3 ops: s1 = R1[m_idx]; s0 = src * s1; s0 = s0 - aux_reg
    STEP_R1M_R1_PLUS,   // 4 ops: s1 = R1[m_idx]; s0 = src * s1; s1 = R1[aux]; s0 = s0 + s1
    STEP_R1M_R1_MINUS,  // 4 ops: s1 = R1[m_idx]; s0 = src * s1; s1 = R1[aux]; s0 = s0 - s1
    STEP_R1M_R2_PLUS,   // 5 ops: s1 = R1[m_idx]; s0 = src * s1; s1 = R2(aux32); s0 = s0 + s1
    STEP_R1M_R2_MINUS,  // 5 ops: s1 = R1[m_idx]; s0 = src * s1; s1 = R2(aux32); s0 = s0 - s1
    // Direct target-to-target R1/R2 offset & small-scale links (all strictly V_snap + s0, s1!):
    STEP_R1_ADD,        // 2 ops: s1 = R1[aux32]; s0 = src + s1
    STEP_R1_SUB,        // 2 ops: s1 = R1[aux32]; s0 = src - s1
    STEP_R2_ADD,        // 3 ops: s1 = R2(aux32); s0 = src + s1
    STEP_R2_SUB,        // 3 ops: s1 = R2(aux32); s0 = src - s1
    STEP_2X_R1_ADD,     // 3 ops: s1 = R1[aux32]; s0 = src + src; s0 = s0 + s1
    STEP_2X_R1_SUB,     // 3 ops: s1 = R1[aux32]; s0 = src + src; s0 = s0 - s1
    STEP_MX_R1_ADD,     // 3 ops: s1 = R1[aux32]; s0 = src * m_reg; s0 = s0 + s1
    STEP_MX_R1_SUB      // 3 ops: s1 = R1[aux32]; s0 = src * m_reg; s0 = s0 - s1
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
    uint8_t bwd_cost;
};

struct LayerItem {
    i64 val;
    int32_t nid;
    uint8_t prio; // 2 = direct root child or uncovered target, 1 = R1/R2 hit, 0 = normal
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

// ---------- Joint Multi-Target Backward Hub-Harvesting Solver Context ----------

struct HubDagContext {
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

    // Debug counters
    int hubs_extracted = 0;
    int hub_net_saved = 0;

    // Pool arrays indexed by slot 0..K-1 (K <= pool_cap <= 45).
    std::vector<i64> pvals;
    std::vector<uint8_t> pregs;
    std::vector<FastDiv> pfast;
    std::vector<uint8_t> p_is_target;
    std::vector<uint8_t> p_is_hub;
    std::vector<uint32_t> p_last_used;
    std::vector<uint32_t> p_use_count;
    int reg_to_slot[64];

    // Remaining unused pool registers (until pool reaches pool_cap = 45).
    std::vector<uint8_t> free_pool_regs;

    // Sorted slot indices
    std::vector<uint8_t> sorted_all_slots;      // ascending by pvals[slot]
    std::vector<uint8_t> sorted_m_ge2_slots;    // pvals[slot] >= 2, ascending
    std::vector<uint8_t> sorted_small_d_slots;  // 2 <= pvals[slot] <= 32, ascending
    std::vector<uint8_t> three_m_slots;         // 8 <= pvals[slot] <= MEDIUM_ANCHOR_MAX

    // Fast lookup maps
    FlatValMap<uint8_t> pool_map;  // val -> reg
    FlatValMap<uint16_t> r1_map;   // val -> idx in r1_vals/r1_entries/r1_fast
    std::vector<i64> r1_vals;
    std::vector<R1Entry> r1_entries;
    std::vector<FastDiv> r1_fast;
    std::vector<uint16_t> r1_sorted_asc;
    std::vector<uint16_t> r1_ge2_desc;
    std::vector<uint16_t> r1_ge16_desc;

    // 16 KB L1-resident bloom filter for r1_map (131,072 bits).
    static constexpr size_t R1_BLOOM_WORDS = 2048;
    static constexpr u64 R1_BLOOM_MASK = (R1_BLOOM_WORDS * 64ULL) - 1ULL;
    u64 r1_bloom[R1_BLOOM_WORDS];

    // Thread-local flat R2 and HubCollision tables.
    R2Table& r2_table;
    HubCollisionTable& hub_table;

    // Medium-only R1 list for ThreeOpTable
    FlatValMap<uint16_t> three_r1_map;
    std::vector<i64> three_r1_vals;
    std::vector<R1Entry> three_r1_entries;

    // Per-slot 2-op residue bitmask tables (indexed by m_slot 0..44)
    std::array<PerMultTwoOpTable, 64> two_plus;
    std::array<PerMultTwoOpTable, 64> two_minus;

    // 3-op residue hash tables
    ThreeOpTable three_plus;
    ThreeOpTable three_minus;

    std::vector<Instr> init_ops;

    // Reusable search buffers
    GenValSet expanded_set;
    std::vector<BeamNode> node_pool;
    std::vector<std::vector<LayerItem>> layers;

    // Per-target backward expansion storage for a phase (up to 32 targets)
    std::vector<std::vector<BeamNode>> bwd_nodes;
    std::vector<std::vector<int32_t>> bwd_stored_nids;
    std::vector<int> cur_best_cost;

    HubDagContext(const Puzzle& p, int bw, int mc, R2Table& r2t, HubCollisionTable& htbl)
        : puzzle(p), vl(p.value_limit), beam_w(bw), max_cost(mc), r2_table(r2t), hub_table(htbl) {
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
            if (v >= 2 && v <= 32) sorted_small_d_slots.push_back(sl);
            if (v >= 8 && v <= MEDIUM_ANCHOR_MAX) three_m_slots.push_back(sl);
        }
    }

    void refresh_r1_sorted_lists() {
        const size_t N = r1_vals.size();
        r1_sorted_asc.resize(N);
        for (size_t i = 0; i < N; ++i) r1_sorted_asc[i] = static_cast<uint16_t>(i);
        std::sort(r1_sorted_asc.begin(), r1_sorted_asc.end(),
                  [&](uint16_t a, uint16_t b) { return r1_vals[a] < r1_vals[b]; });

        r1_ge2_desc.clear();
        r1_ge2_desc.reserve(N);
        r1_ge16_desc.clear();
        r1_ge16_desc.reserve(N);
        for (size_t ri = N; ri > 0; --ri) {
            uint16_t idx = r1_sorted_asc[ri - 1];
            i64 v = r1_vals[idx];
            if (v < 2) break;
            r1_ge2_desc.push_back(idx);
            if (v >= 16) r1_ge16_desc.push_back(idx);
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
        bool is_hub;
    };

    // Commit a batch of harvested actions while maintaining the ZERO STALE-REGISTER INVARIANT.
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
                if (pool_map.find(act.val) != nullptr) continue;
                const uint8_t sl = static_cast<uint8_t>(pvals.size());
                pvals.push_back(act.val);
                pregs.push_back(act.reg);
                FastDiv fd;
                fd.init(act.val);
                pfast.push_back(fd);
                p_is_target.push_back(act.is_target ? 1 : 0);
                p_is_hub.push_back(act.is_hub ? 1 : 0);
                p_last_used.push_back(++clock_tick);
                p_use_count.push_back(0);
                reg_to_slot[act.reg] = sl;
                pool_map.insert_if_absent(act.val, act.reg);
                new_slots.push_back(sl);
            }
            if (new_slots.empty()) return;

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

        // At least one register was overwritten/evicted -> rebuild cleanly!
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
                p_is_hub.push_back(act.is_hub ? 1 : 0);
                p_last_used.push_back(++clock_tick);
                p_use_count.push_back(0);
                reg_to_slot[act.reg] = sl;
                if (act.val <= MEDIUM_ANCHOR_MAX) touched_med_slots.push_back(sl);
            } else {
                const uint8_t sl = static_cast<uint8_t>(act.victim_slot);
                pvals[sl] = act.val;
                pfast[sl].init(act.val);
                p_is_target[sl] = act.is_target ? 1 : 0;
                p_is_hub[sl] = act.is_hub ? 1 : 0;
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

    // Build initial seed dictionary up to K_seed (45-pool + 3-scratch: s0, s1, s2).
    // Supports standard log-spaced seed AND anti-collision / odd-diverse seed maximizing |R1|/|R2|.
    bool build_seed_dictionary(int target_K_seed, i64 seed_max_d,
                               const std::vector<i64>& uncovered_sorted,
                               bool anti_collision) {
        const int R = puzzle.registers;
        const int n_sv = static_cast<int>(puzzle.starting_values.size());
        if (R < 5 || R > 62) return false;
        pool_cap = R - 3;

        pvals.clear();
        pregs.clear();
        pfast.clear();
        p_is_target.clear();
        p_is_hub.clear();
        p_last_used.clear();
        p_use_count.clear();
        free_pool_regs.clear();
        init_ops.clear();
        std::memset(reg_to_slot, -1, sizeof(reg_to_slot));
        pool_map.init(64);
        clock_tick = 1;
        hubs_extracted = 0;
        hub_net_saved = 0;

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
                p_is_hub.push_back(0);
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
            p_is_hub.push_back(0);
            p_last_used.push_back(++clock_tick);
            p_use_count.push_back(0);
            reg_to_slot[one_reg] = sl;
        }

        int max_possible_K = static_cast<int>(pvals.size() + (avail.size() - avail_ptr));
        int eff_K = std::min(target_K_seed, max_possible_K);
        int n_add = std::max(0, eff_K - static_cast<int>(pvals.size()));

        i64 L = std::min(vl, seed_max_d);
        if (L >= 2 && n_add > 0) {
            auto is_uncovered = [&](i64 v) -> bool {
                auto it = std::lower_bound(uncovered_sorted.begin(), uncovered_sorted.end(), v);
                return it != uncovered_sorted.end() && *it == v;
            };

            // Maintain an incremental R1 membership set for anti-collision scoring.
            GenValSet r1_seen;
            if (anti_collision) {
                r1_seen.init(16384);
                const i128 vl128 = static_cast<i128>(vl);
                for (size_t i = 0; i < pvals.size(); ++i) {
                    r1_seen.insert(pvals[i]);
                    for (size_t j = i; j < pvals.size(); ++j) {
                        i64 a = pvals[i], b = pvals[j];
                        i128 s = static_cast<i128>(a) + b;
                        if (s <= vl128) r1_seen.insert(static_cast<i64>(s));
                        i128 p = static_cast<i128>(a) * b;
                        if (p <= vl128) r1_seen.insert(static_cast<i64>(p));
                        if (a > b) {
                            r1_seen.insert(a - b);
                            if (b >= 2 && (a % b) == 0) r1_seen.insert(a / b);
                        } else if (b > a) {
                            r1_seen.insert(b - a);
                            if (a >= 2 && (b % a) == 0) r1_seen.insert(b / a);
                        }
                    }
                }
            }

            struct SeedCand {
                i64 val;
                Instr ins;
                double pre_score;
            };
            std::vector<SeedCand> cands;
            cands.reserve(256);
            GenValSet cand_dedup;
            if (anti_collision) cand_dedup.init(4096);

            const i128 vl128 = static_cast<i128>(vl);

            for (int step = 0; step < n_add; ++step) {
                double target_scale;
                if (n_add == 1) {
                    target_scale = static_cast<double>(L);
                } else {
                    double frac = static_cast<double>(step) / static_cast<double>(n_add - 1);
                    target_scale = 2.0 * std::pow(static_cast<double>(L) / 2.0, frac);
                }
                double log_target = std::log(std::max(1.0, target_scale));

                const size_t cur_n = pvals.size();
                bool found_cand = false;
                i64 best_val = 0;
                Instr best_ins{0, 0, 0, 0};

                if (!anti_collision) {
                    double best_score = 1e30;
                    auto consider = [&](i64 val, uint8_t op, uint8_t ra, uint8_t rb) {
                        if (val < 1 || val > vl) return;
                        if (pool_map.find(val) != nullptr) return;
                        double score = std::fabs(std::log(static_cast<double>(val)) - log_target);
                        if (target_scale >= 16.0) {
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
                            i128 s = static_cast<i128>(a) + b;
                            if (s <= vl128) consider(static_cast<i64>(s), OP_ADD, ra, rb);
                            i128 p = static_cast<i128>(a) * b;
                            if (p <= vl128) consider(static_cast<i64>(p), OP_MUL, ra, rb);
                            if (a > b) consider(a - b, OP_SUB, ra, rb);
                            else if (b > a) consider(b - a, OP_SUB, rb, ra);
                            if (b >= 2 && a >= b && (a % b) == 0) consider(a / b, OP_DIV, ra, rb);
                            else if (a >= 2 && b > a && (b % a) == 0) consider(b / a, OP_DIV, rb, ra);
                        }
                    }
                } else {
                    // Anti-collision / odd-diverse seed: shortlist near target scale, then pick
                    // the candidate that adds the MOST new distinct R1 values!
                    cands.clear();
                    cand_dedup.clear();
                    auto consider_ac = [&](i64 val, uint8_t op, uint8_t ra, uint8_t rb) {
                        if (val < 1 || val > vl) return;
                        if (pool_map.find(val) != nullptr) return;
                        if (!cand_dedup.insert(val)) return;
                        double dist = std::fabs(std::log(static_cast<double>(val)) - log_target);
                        double pre = dist;
                        if (target_scale >= 8.0) {
                            if ((val & 1LL) == 0) pre += 0.24;
                            if ((val & 3LL) == 0) pre += 0.14;
                            if ((val % 3) == 0) pre += 0.10;
                            if ((val % 5) == 0) pre += 0.06;
                            if ((val % 7) == 0) pre += 0.04;
                            for (size_t k = 0; k < cur_n; ++k) {
                                i64 dk = pvals[k];
                                if (dk >= 6 && (val % dk == 0 || (val >= 6 && dk % val == 0))) {
                                    pre += 0.14;
                                    break;
                                }
                            }
                        }
                        if (dist < 1.1 && is_uncovered(val)) pre -= 0.75;
                        cands.push_back({val, {op, ra, rb, 0}, pre});
                    };

                    for (size_t i = 0; i < cur_n; ++i) {
                        const i64 a = pvals[i];
                        const uint8_t ra = pregs[i];
                        for (size_t j = i; j < cur_n; ++j) {
                            const i64 b = pvals[j];
                            const uint8_t rb = pregs[j];
                            i128 s = static_cast<i128>(a) + b;
                            if (s <= vl128) consider_ac(static_cast<i64>(s), OP_ADD, ra, rb);
                            i128 p = static_cast<i128>(a) * b;
                            if (p <= vl128) consider_ac(static_cast<i64>(p), OP_MUL, ra, rb);
                            if (a > b) consider_ac(a - b, OP_SUB, ra, rb);
                            else if (b > a) consider_ac(b - a, OP_SUB, rb, ra);
                            if (b >= 2 && a >= b && (a % b) == 0) consider_ac(a / b, OP_DIV, ra, rb);
                            else if (a >= 2 && b > a && (b % a) == 0) consider_ac(b / a, OP_DIV, rb, ra);
                        }
                    }

                    if (!cands.empty()) {
                        const size_t top_k = std::min<size_t>(cands.size(), 24);
                        std::partial_sort(cands.begin(), cands.begin() + top_k, cands.end(),
                                          [](const SeedCand& a, const SeedCand& b) {
                                              return a.pre_score < b.pre_score;
                                          });
                        double best_comb = -1e30;
                        const double denom = std::max(1.0, static_cast<double>(cur_n) * 3.0);
                        for (size_t ci = 0; ci < top_k; ++ci) {
                            const i64 v = cands[ci].val;
                            int new_r1 = 0;
                            // Self ops
                            if (static_cast<i128>(v) + v <= vl128 && !r1_seen.contains(v + v)) ++new_r1;
                            if (v >= 2 && static_cast<i128>(v) * v <= vl128 && !r1_seen.contains(v * v)) ++new_r1;
                            for (size_t k = 0; k < cur_n; ++k) {
                                i64 b = pvals[k];
                                i128 s = static_cast<i128>(v) + b;
                                if (s <= vl128 && !r1_seen.contains(static_cast<i64>(s))) ++new_r1;
                                i128 p = static_cast<i128>(v) * b;
                                if (p <= vl128 && !r1_seen.contains(static_cast<i64>(p))) ++new_r1;
                                if (v > b) {
                                    if (!r1_seen.contains(v - b)) ++new_r1;
                                    if (b >= 2 && (v % b) == 0 && !r1_seen.contains(v / b)) ++new_r1;
                                } else if (b > v) {
                                    if (!r1_seen.contains(b - v)) ++new_r1;
                                    if (v >= 2 && (b % v) == 0 && !r1_seen.contains(b / v)) ++new_r1;
                                }
                            }
                            double r1_gain = static_cast<double>(new_r1) / denom;
                            double comb = r1_gain * 1.15 - cands[ci].pre_score * 0.65;
                            if (!found_cand || comb > best_comb) {
                                found_cand = true;
                                best_comb = comb;
                                best_val = v;
                                best_ins = cands[ci].ins;
                            }
                        }
                    }
                }

                if (!found_cand) break;
                uint8_t dest_reg = avail[avail_ptr++];
                best_ins.d = dest_reg;
                init_ops.push_back(best_ins);

                if (anti_collision) {
                    r1_seen.insert(best_val);
                    if (static_cast<i128>(best_val) + best_val <= vl128) r1_seen.insert(best_val + best_val);
                    if (best_val >= 2 && static_cast<i128>(best_val) * best_val <= vl128) {
                        r1_seen.insert(best_val * best_val);
                    }
                    for (size_t k = 0; k < pvals.size(); ++k) {
                        i64 b = pvals[k];
                        i128 s = static_cast<i128>(best_val) + b;
                        if (s <= vl128) r1_seen.insert(static_cast<i64>(s));
                        i128 p = static_cast<i128>(best_val) * b;
                        if (p <= vl128) r1_seen.insert(static_cast<i64>(p));
                        if (best_val > b) {
                            r1_seen.insert(best_val - b);
                            if (b >= 2 && (best_val % b) == 0) r1_seen.insert(best_val / b);
                        } else if (b > best_val) {
                            r1_seen.insert(b - best_val);
                            if (best_val >= 2 && (b % best_val) == 0) r1_seen.insert(b / best_val);
                        }
                    }
                }

                uint8_t sl = static_cast<uint8_t>(pvals.size());
                pool_map.insert_if_absent(best_val, dest_reg);
                pvals.push_back(best_val);
                pregs.push_back(dest_reg);
                FastDiv fd;
                fd.init(best_val);
                pfast.push_back(fd);
                p_is_target.push_back(is_uncovered(best_val) ? 1 : 0);
                p_is_hub.push_back(0);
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

    // ---------- Emitters (strictly using ONLY V_snap + s0, s1; NEVER touching s2!) ----------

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

    inline void emit_r3(const R3Hit& hit, std::vector<Instr>& out) const {
        if (!hit.is_r1r1) {
            emit_r2_packed(hit.r2_recipe, s0, out);
            if (hit.rc == R2_SELF_RC) {
                out.push_back({(hit.op == R2_OP_ADD) ? OP_ADD : OP_MUL, s0, s0, s0});
            } else if (hit.op == R2_OP_ADD) {
                out.push_back({OP_ADD, s0, hit.rc, s0});
            } else if (hit.op == R2_OP_SUB) {
                out.push_back({OP_SUB, s0, hit.rc, s0});
            } else if (hit.op == R2_OP_RSUB) {
                out.push_back({OP_SUB, hit.rc, s0, s0});
            } else if (hit.op == R2_OP_MUL) {
                out.push_back({OP_MUL, s0, hit.rc, s0});
            } else if (hit.op == R2_OP_DIV) {
                out.push_back({OP_DIV, s0, hit.rc, s0});
            } else {
                out.push_back({OP_DIV, hit.rc, s0, s0});
            }
        } else {
            emit_r1(hit.r1_a, s0, out);
            emit_r1(hit.r1_b, s1, out);
            out.push_back({hit.op, s0, s1, s0});
        }
    }

    inline void emit_r4(const R4Hit& hit, std::vector<Instr>& out) const {
        emit_r2_packed(hit.r2_recipe, s0, out);
        emit_r1(hit.r1_idx, s1, out);
        if (hit.op == R2_OP_ADD) {
            out.push_back({OP_ADD, s0, s1, s0});
        } else if (hit.op == R2_OP_SUB) {
            out.push_back({OP_SUB, s0, s1, s0});
        } else if (hit.op == R2_OP_RSUB) {
            out.push_back({OP_SUB, s1, s0, s0});
        } else if (hit.op == R2_OP_MUL) {
            out.push_back({OP_MUL, s0, s1, s0});
        } else if (hit.op == R2_OP_DIV) {
            out.push_back({OP_DIV, s0, s1, s0});
        } else {
            out.push_back({OP_DIV, s1, s0, s0});
        }
    }

    // Reconstruct forward ops from `start_nid` (held in `start_reg`, which is read-only!)
    // up to root of `nodes` (writing into `s0` using ONLY `V_snap` + `start_reg` + `s0, s1`).
    bool emit_bwd_chain(const std::vector<BeamNode>& nodes, int32_t start_nid,
                        uint8_t start_reg, std::vector<Instr>& out) const {
        if (start_nid < 0 || static_cast<size_t>(start_nid) >= nodes.size()) return false;
        std::vector<int32_t> path;
        for (int32_t cur = start_nid; cur != -1; cur = nodes[static_cast<size_t>(cur)].parent) {
            path.push_back(cur);
        }
        if (path.size() < 2) return false;

        uint8_t src_reg = start_reg;
        for (size_t p = 0; p + 1 < path.size(); ++p) {
            const BeamNode& node = nodes[static_cast<size_t>(path[p])];
            const uint8_t mreg = static_cast<uint8_t>(node.m_idx);
            switch (static_cast<StepKind>(node.kind)) {
                case STEP_DIV_M:
                    out.push_back({OP_MUL, src_reg, mreg, s0});
                    break;
                case STEP_MUL_D:
                    out.push_back({OP_DIV, src_reg, mreg, s0});
                    break;
                case STEP_SQRT:
                    out.push_back({OP_MUL, src_reg, src_reg, s0});
                    break;
                case STEP_HALF:
                    out.push_back({OP_ADD, src_reg, src_reg, s0});
                    break;
                case STEP_SUB_R:
                    out.push_back({OP_ADD, src_reg, static_cast<uint8_t>(node.aux32), s0});
                    break;
                case STEP_ADD_R:
                    out.push_back({OP_SUB, src_reg, static_cast<uint8_t>(node.aux32), s0});
                    break;
                case STEP_RSUB:
                    out.push_back({OP_SUB, static_cast<uint8_t>(node.aux32), src_reg, s0});
                    break;
                case STEP_2OP_PLUS:
                    out.push_back({OP_MUL, src_reg, mreg, s0});
                    out.push_back({OP_ADD, s0, static_cast<uint8_t>(node.aux32), s0});
                    break;
                case STEP_2OP_MINUS:
                    out.push_back({OP_MUL, src_reg, mreg, s0});
                    out.push_back({OP_SUB, s0, static_cast<uint8_t>(node.aux32), s0});
                    break;
                case STEP_3OP_PLUS:
                    emit_three_r1(static_cast<uint16_t>(node.aux32), s1, out);
                    out.push_back({OP_MUL, src_reg, mreg, s0});
                    out.push_back({OP_ADD, s0, s1, s0});
                    break;
                case STEP_3OP_MINUS:
                    emit_three_r1(static_cast<uint16_t>(node.aux32), s1, out);
                    out.push_back({OP_MUL, src_reg, mreg, s0});
                    out.push_back({OP_SUB, s0, s1, s0});
                    break;
                case STEP_R1M_EXACT:
                    emit_r1(node.m_idx, s1, out);
                    out.push_back({OP_MUL, src_reg, s1, s0});
                    break;
                case STEP_R1M_V_PLUS:
                    emit_r1(node.m_idx, s1, out);
                    out.push_back({OP_MUL, src_reg, s1, s0});
                    out.push_back({OP_ADD, s0, static_cast<uint8_t>(node.aux32), s0});
                    break;
                case STEP_R1M_V_MINUS:
                    emit_r1(node.m_idx, s1, out);
                    out.push_back({OP_MUL, src_reg, s1, s0});
                    out.push_back({OP_SUB, s0, static_cast<uint8_t>(node.aux32), s0});
                    break;
                case STEP_R1M_R1_PLUS:
                    emit_r1(node.m_idx, s1, out);
                    out.push_back({OP_MUL, src_reg, s1, s0});
                    emit_r1(static_cast<uint16_t>(node.aux32), s1, out);
                    out.push_back({OP_ADD, s0, s1, s0});
                    break;
                case STEP_R1M_R1_MINUS:
                    emit_r1(node.m_idx, s1, out);
                    out.push_back({OP_MUL, src_reg, s1, s0});
                    emit_r1(static_cast<uint16_t>(node.aux32), s1, out);
                    out.push_back({OP_SUB, s0, s1, s0});
                    break;
                case STEP_R1M_R2_PLUS:
                    emit_r1(node.m_idx, s1, out);
                    out.push_back({OP_MUL, src_reg, s1, s0});
                    emit_r2_packed(node.aux32, s1, out);
                    out.push_back({OP_ADD, s0, s1, s0});
                    break;
                case STEP_R1M_R2_MINUS:
                    emit_r1(node.m_idx, s1, out);
                    out.push_back({OP_MUL, src_reg, s1, s0});
                    emit_r2_packed(node.aux32, s1, out);
                    out.push_back({OP_SUB, s0, s1, s0});
                    break;
                case STEP_R1_ADD:
                    emit_r1(static_cast<uint16_t>(node.aux32), s1, out);
                    out.push_back({OP_ADD, src_reg, s1, s0});
                    break;
                case STEP_R1_SUB:
                    emit_r1(static_cast<uint16_t>(node.aux32), s1, out);
                    out.push_back({OP_SUB, src_reg, s1, s0});
                    break;
                case STEP_R2_ADD:
                    emit_r2_packed(node.aux32, s1, out);
                    out.push_back({OP_ADD, src_reg, s1, s0});
                    break;
                case STEP_R2_SUB:
                    emit_r2_packed(node.aux32, s1, out);
                    out.push_back({OP_SUB, src_reg, s1, s0});
                    break;
                case STEP_2X_R1_ADD:
                    emit_r1(static_cast<uint16_t>(node.aux32), s1, out);
                    out.push_back({OP_ADD, src_reg, src_reg, s0});
                    out.push_back({OP_ADD, s0, s1, s0});
                    break;
                case STEP_2X_R1_SUB:
                    emit_r1(static_cast<uint16_t>(node.aux32), s1, out);
                    out.push_back({OP_ADD, src_reg, src_reg, s0});
                    out.push_back({OP_SUB, s0, s1, s0});
                    break;
                case STEP_MX_R1_ADD:
                    emit_r1(static_cast<uint16_t>(node.aux32), s1, out);
                    out.push_back({OP_MUL, src_reg, mreg, s0});
                    out.push_back({OP_ADD, s0, s1, s0});
                    break;
                case STEP_MX_R1_SUB:
                    emit_r1(static_cast<uint16_t>(node.aux32), s1, out);
                    out.push_back({OP_MUL, src_reg, mreg, s0});
                    out.push_back({OP_SUB, s0, s1, s0});
                    break;
                default:
                    return false;
            }
            src_reg = s0;
        }
        return true;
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
                return {true, false, rec, 0, 0, R2_OP_ADD, R2_SELF_RC};
            }
        }
        if (x >= 4 && x128 <= r2m128 * r2m128) {
            i64 sr = exact_isqrt(x);
            if (sr <= r2_table.max_val && static_cast<i128>(sr) * sr == x128) {
                if (r2_table.find(sr, rec)) {
                    return {true, false, rec, 0, 0, R2_OP_MUL, R2_SELF_RC};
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
                if (x > c && (x - c) <= r2_table.max_val && r2_table.find(x - c, rec)) {
                    return {true, false, rec, 0, 0, R2_OP_ADD, rc};
                }
                if (x128 + c <= vl128 && x128 + c <= r2m128 && r2_table.find(x + c, rec)) {
                    return {true, false, rec, 0, 0, R2_OP_SUB, rc};
                }
                if (c > x && (c - x) <= r2_table.max_val && r2_table.find(c - x, rec)) {
                    return {true, false, rec, 0, 0, R2_OP_RSUB, rc};
                }
                if (can_mul_up && c >= 2) {
                    i128 xc = x128 * static_cast<i128>(c);
                    if (xc <= vl128 && xc <= r2m128) {
                        if (r2_table.find(static_cast<i64>(xc), rec)) {
                            return {true, false, rec, 0, 0, R2_OP_DIV, rc};
                        }
                    } else {
                        can_mul_up = false;
                    }
                }
                if (x >= 2 && c >= x + x) {
                    i64 q, rem;
                    fd_x.divmod(c, q, rem);
                    if (rem == 0 && q <= r2_table.max_val && r2_table.find(q, rec)) {
                        return {true, false, rec, 0, 0, R2_OP_RDIV, rc};
                    }
                }
            }
            if (c >= 2 && x >= c && x128 <= r2m128 * static_cast<i128>(c)) {
                i64 q, rem;
                pfast[sl].divmod(x, q, rem);
                if (rem == 0 && q <= r2_table.max_val && r2_table.find(q, rec)) {
                    return {true, false, rec, 0, 0, R2_OP_MUL, rc};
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
                        return {true, true, 0, idx, *p, OP_ADD, 0};
                    }
                }
                if (v > x && (v - x) <= r1_max) {
                    if (const uint16_t* p = r1_find_fast(v - x)) {
                        return {true, true, 0, idx, *p, OP_SUB, 0};
                    }
                }
            }
            if (v >= 2 && v <= sx && x128 <= r1m128 * static_cast<i128>(v)) {
                i64 q, rem;
                r1_fast[idx].divmod(x, q, rem);
                if (rem == 0 && q <= r1_max) {
                    if (const uint16_t* p = r1_find_fast(q)) {
                        return {true, true, 0, idx, *p, OP_MUL, 0};
                    }
                }
            }
            if (can_mul_up && v >= 2) {
                i128 xv = x128 * static_cast<i128>(v);
                if (xv <= vl128 && xv <= r1m128) {
                    if (const uint16_t* p = r1_find_fast(static_cast<i64>(xv))) {
                        return {true, true, 0, *p, idx, OP_DIV, 0};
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
                        return {true, rec, idx, R2_OP_ADD};
                    }
                    if (x128 + v1 <= vl128 && x128 + v1 <= r2m128 && r2_table.find(x + v1, rec)) {
                        return {true, rec, idx, R2_OP_SUB};
                    }
                }
                if (v1 >= 2 && v1 <= half_x && x128 <= r2m128 * static_cast<i128>(v1)) {
                    i64 q, rem;
                    r1_fast[idx].divmod(x, q, rem);
                    if (rem == 0 && q <= r2_table.max_val && r2_table.find(q, rec)) {
                        return {true, rec, idx, R2_OP_MUL};
                    }
                }
                if (can_mul_up && v1 >= 2) {
                    i128 xv = x128 * static_cast<i128>(v1);
                    if (xv <= vl128 && xv <= r2m128) {
                        if (r2_table.find(static_cast<i64>(xv), rec)) {
                            return {true, rec, idx, R2_OP_DIV};
                        }
                    } else {
                        can_mul_up = false;
                    }
                }
            } else if (v1 > x) {
                if (can_add_sub) {
                    if (x128 + v1 <= vl128 && x128 + v1 <= r2m128 && r2_table.find(x + v1, rec)) {
                        return {true, rec, idx, R2_OP_SUB};
                    }
                    if ((v1 - x) <= r2_table.max_val && r2_table.find(v1 - x, rec)) {
                        return {true, rec, idx, R2_OP_RSUB};
                    }
                }
                if (can_mul_up && v1 >= 2) {
                    i128 xv = x128 * static_cast<i128>(v1);
                    if (xv <= vl128 && xv <= r2m128) {
                        if (r2_table.find(static_cast<i64>(xv), rec)) {
                            return {true, rec, idx, R2_OP_DIV};
                        }
                    } else {
                        can_mul_up = false;
                    }
                }
                if (x >= 2 && static_cast<i128>(v1) >= two_x128) {
                    i64 q, rem;
                    fd_x.divmod(v1, q, rem);
                    if (rem == 0 && q <= r2_table.max_val && r2_table.find(q, rec)) {
                        return {true, rec, idx, R2_OP_RDIV};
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

    inline int quick_est_build_cost(i64 x) const {
        if (x < 1 || x > vl) return INF_COST;
        if (x <= d_max && pool_map.find(x) != nullptr) return 0;
        if (x <= r1_max && r1_find_fast(x) != nullptr) return 1;
        if (r2_table.contains(x)) return 2;
        const double log_b = std::max(4.0, std::log2(static_cast<double>(std::max<i64>(16, med_d_max))));
        const double bits = std::log2(static_cast<double>(std::max<i64>(2, x)));
        int est = static_cast<int>(std::floor((bits / log_b) * 1.45)) + 2;
        return std::max(3, std::min(est, 16));
    }

    // ---------- Single-Value Backward Beam Search (strictly V_snap + s0, s1) ----------

    SearchResult search(i64 val, int budget, int cur_beam_w = -1, bool enable_deep_scans = true) {
        SearchResult res;
        if (budget < 0 || val < 1 || val > vl) return res;
        const int eff_beam_w = (cur_beam_w > 0) ? cur_beam_w : beam_w;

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
                emit_r1(*r1p, s0, res.ops);
                return res;
            }
        }
        if (budget == 1) return res;

        {
            uint32_t r2_rec = 0;
            if (lookup_r2(val, r2_rec, true)) {
                res.found = true;
                res.cost = 2;
                emit_r2_packed(r2_rec, s0, res.ops);
                return res;
            }
        }
        if (budget == 2) return res;

        {
            R3Hit r3 = check_r3(val, true);
            if (r3.found) {
                res.found = true;
                res.cost = 3;
                emit_r3(r3, res.ops);
                return res;
            }
        }
        if (budget == 3) return res;

        if (enable_deep_scans) {
            R4Hit r4 = check_r4(val);
            if (r4.found) {
                res.found = true;
                res.cost = 4;
                emit_r4(r4, res.ops);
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
        std::vector<i64> layer_cap(static_cast<size_t>(eff_max_cost) + 1,
                                   std::numeric_limits<i64>::max());
        for (int g = 0; g <= eff_max_cost; ++g) layers[g].clear();

        node_pool.push_back({val, -1, 0, 0, STEP_NONE, 0});
        layers[0].push_back({val, 0, 2});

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
                    node_pool.push_back({q, parent_idx, aux32, m_idx, static_cast<uint8_t>(kind),
                                         static_cast<uint8_t>(next_g)});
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
                    node_pool.push_back({q, parent_idx, aux32, m_idx, static_cast<uint8_t>(kind),
                                         static_cast<uint8_t>(next_g)});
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
                    node_pool.push_back({q, parent_idx, aux32, m_idx, static_cast<uint8_t>(kind),
                                         static_cast<uint8_t>(next_g)});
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
            node_pool.push_back({q, parent_idx, aux32, m_idx, static_cast<uint8_t>(kind),
                                 static_cast<uint8_t>(next_g)});
            layers[next_g].push_back({q, nid, 0});
            if (layers[next_g].size() >= compact_thresh) {
                compact_layer(next_g);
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

            const int g1 = g + 1;
            const int g2 = g + 2;
            const int g3 = g + 3;
            const int g4 = g + 4;
            const int g5 = g + 5;

            if (enable_deep_scans && !r1_ge16_desc.empty() && g <= 3 && g3 < best_total) {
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
                                    goto search_minus_branch;
                                }
                            }
                            const bool q_ok4 = (q < cap_g4) || (q <= term_bound);
                            if (can_g4 && q_ok4 && (g == 0 || M >= 128 || q <= 2000000LL) &&
                                g4 < best_total && rem <= r1_max) {
                                if (const uint16_t* vr = r1_find_fast(rem)) {
                                    push_child(g4, q, nid, *vr, mi, STEP_R1M_R1_PLUS);
                                    goto search_minus_branch;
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

                    search_minus_branch:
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

                    if (do_g3 && m >= 8 && m <= MEDIUM_ANCHOR_MAX && g3 < best_total) {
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

        res.ops.clear();
        res.ops.reserve(static_cast<size_t>(best_total));
        uint8_t src_reg = s0;

        if (best_term == TERM_POOL) {
            src_reg = best_term_preg;
        } else if (best_term == TERM_R1) {
            emit_r1(best_term_r1, s0, res.ops);
            src_reg = s0;
        } else if (best_term == TERM_R2) {
            emit_r2_packed(best_term_r2_rec, s0, res.ops);
            src_reg = s0;
        } else if (best_term == TERM_R3) {
            emit_r3(best_term_r3, res.ops);
            src_reg = s0;
        } else if (best_term == TERM_R4) {
            emit_r4(best_term_r4, res.ops);
            src_reg = s0;
        }

        if (best_node > 0) {
            if (!emit_bwd_chain(node_pool, best_node, src_reg, res.ops)) {
                return SearchResult{};
            }
        }

        res.found = true;
        res.cost = static_cast<int>(res.ops.size());
        return res;
    }

    // ---------- Wide Multi-Target Backward Expansion (Per Uncovered Target T_i) ----------

    // Fast exact/near-exact direct pool link cost upper bound for T_i (microseconds).
    int quick_direct_link_upper_bound(i64 T) const {
        if (T <= d_max && pool_map.find(T) != nullptr) return 0;
        if (T <= r1_max && r1_find_fast(T) != nullptr) return 1;
        if (r2_table.contains(T)) return 2;
        if (check_r3_v2c(T).found) return 3;

        int best = max_cost;
        const i128 vl128 = static_cast<i128>(vl);
        for (size_t sl = 0; sl < pvals.size(); ++sl) {
            const i64 P = pvals[sl];
            if (static_cast<i128>(P) + P == static_cast<i128>(T) ||
                static_cast<i128>(P) * P == static_cast<i128>(T)) {
                return 1;
            }
            i64 delta = (T > P) ? (T - P) : (P - T);
            int dc = fast_cost_le2(delta);
            if (dc <= 2 && dc + 1 < best) best = dc + 1;

            if (P >= 2 && static_cast<i128>(P) * 2 <= vl128 && T >= P) {
                i64 q0 = (T + P / 2) / P;
                if (q0 < 2) q0 = 2;
                for (i64 q = std::max<i64>(2, q0 - 1); q <= q0 + 1; ++q) {
                    i128 b128 = static_cast<i128>(q) * P;
                    if (b128 > vl128) continue;
                    i64 base = static_cast<i64>(b128);
                    i64 dlt = (T > base) ? (T - base) : (base - T);
                    int qc = (q == 2) ? 0 : fast_cost_le2(q);
                    int dc2 = (dlt == 0) ? 0 : fast_cost_le2(dlt);
                    if (qc <= 2 && dc2 <= 2) {
                        int tot = (q == 2 ? 1 : qc + 1) + (dlt > 0 ? dc2 + 1 : 0);
                        if (tot < best) best = tot;
                    }
                }
            }
            if (P > T) {
                i64 d0 = (P + T / 2) / T;
                if (d0 < 2) d0 = 2;
                for (i64 d = std::max<i64>(2, d0 - 1); d <= d0 + 1; ++d) {
                    if (d > P || (P % d) != 0) continue;
                    i64 base = P / d;
                    i64 dlt = (T > base) ? (T - base) : (base - T);
                    int dc_d = fast_cost_le2(d);
                    int dc_o = (dlt == 0) ? 0 : fast_cost_le2(dlt);
                    if (dc_d <= 2 && dc_o <= 2) {
                        int tot = (dc_d + 1) + (dlt > 0 ? dc_o + 1 : 0);
                        if (tot < best) best = tot;
                    }
                }
            }
        }
        return best;
    }

    // Expand one uncovered target `ti` backward up to `max_bwd = min(7, cur_best_cost[ti] - 2)`,
    // keeping up to W_layer = 600 states per layer and ~2,000 total distinct ancestors.
    void expand_target_backward(size_t ti, i64 T,
                                const FlatValMap<uint8_t>& uncov_target_map) {
        auto& nodes = bwd_nodes[ti];
        auto& stored = bwd_stored_nids[ti];
        nodes.clear();
        stored.clear();
        nodes.reserve(2560);
        stored.reserve(2200);

        nodes.push_back({T, -1, 0, 0, STEP_NONE, 0});
        stored.push_back(0);

        // Quick exact terminal / direct-link upper bound at root T.
        int best_c = quick_direct_link_upper_bound(T);
        if (best_c > 3 && check_r3_r1r1(T).found) best_c = 3;
        if (best_c > 4 && check_r4(T).found) best_c = 4;

        if (best_c <= 2) {
            cur_best_cost[ti] = best_c;
            return;
        }

        int max_bwd = std::min(7, best_c - 2);
        if (max_bwd <= 0) {
            cur_best_cost[ti] = best_c;
            return;
        }

        // Per-layer storage & expansion widths (W_layer <= 600, total stored <= ~2,000).
        static constexpr size_t LAYER_KEEP[8] = {1, 240, 480, 600, 320, 180, 100, 80};
        static constexpr size_t LAYER_EXP_2OP[8] = {1, 140, 140, 80, 40, 0, 0, 0};
        static constexpr size_t LAYER_EXP_3OP[8] = {1, 60, 50, 20, 0, 0, 0, 0};
        static constexpr size_t MAX_TOTAL_STORED = 2000;

        expanded_set.clear();
        for (int g = 0; g <= 7; ++g) layers[g].clear();
        layers[0].push_back({T, 0, 2});

        const i128 vl128 = static_cast<i128>(vl);
        bool hit_any_terminal = (best_c < max_cost);

        auto push_bwd = [&](int next_g, i64 q, int32_t parent_idx, uint32_t aux32,
                            uint16_t m_idx, StepKind kind, bool from_root) {
            if (next_g > max_bwd || q < 1 || q > vl) return;

            // Terminal checks: update cur_best_cost[ti] accurately!
            if (q <= d_max && pool_map.find(q) != nullptr) {
                if (next_g < best_c) {
                    best_c = next_g;
                    hit_any_terminal = true;
                    max_bwd = std::min(max_bwd, std::max(0, best_c - 2));
                }
                return;  // q in V is not a candidate hub
            }

            uint8_t prio = 0;
            if (from_root || uncov_target_map.find(q) != nullptr) {
                prio = 2;
            }
            if (q <= r1_max && r1_find_fast(q) != nullptr) {
                if (next_g + 1 < best_c) {
                    best_c = next_g + 1;
                    hit_any_terminal = true;
                    max_bwd = std::min(max_bwd, std::max(0, best_c - 2));
                }
                if (prio < 1) prio = 1;
            } else if (next_g + 2 < best_c && q <= r2_table.max_val && r2_table.contains(q)) {
                best_c = next_g + 2;
                hit_any_terminal = true;
                max_bwd = std::min(max_bwd, std::max(0, best_c - 2));
                if (prio < 1) prio = 1;
            }

            if (next_g > max_bwd) return;
            if (expanded_set.contains(q)) return;

            // Keep layers[next_g] bounded before sorting so memory stays tight.
            auto& lvec = layers[next_g];
            if (lvec.size() >= 2400 && prio == 0) return;

            int32_t nid = static_cast<int32_t>(nodes.size());
            nodes.push_back({q, parent_idx, aux32, m_idx, static_cast<uint8_t>(kind),
                             static_cast<uint8_t>(next_g)});
            lvec.push_back({q, nid, prio});
        };

        for (int g = 0; g <= max_bwd; ++g) {
            auto& cur = layers[g];
            if (cur.empty()) continue;

            if (g == 0) {
                expanded_set.insert(T);
            } else {
                // Sort by (val asc) to deduplicate, keeping highest prio for each val,
                // then retain priority items (direct root children / targets / R1 / R2) + smallest states!
                std::sort(cur.begin(), cur.end(), [](const LayerItem& a, const LayerItem& b) {
                    if (a.val != b.val) return a.val < b.val;
                    return a.prio > b.prio;
                });

                // Deduplicate against same-layer duplicates and earlier layers (expanded_set).
                size_t uniq_w = 0;
                i64 prev_v = -1;
                for (size_t i = 0; i < cur.size(); ++i) {
                    if (cur[i].val == prev_v) continue;
                    prev_v = cur[i].val;
                    if (expanded_set.contains(cur[i].val)) continue;
                    cur[uniq_w++] = cur[i];
                }
                cur.resize(uniq_w);

                const size_t rem_budget = (stored.size() < MAX_TOTAL_STORED)
                                              ? (MAX_TOTAL_STORED - stored.size())
                                              : 0;
                const size_t keep_lim = std::min(LAYER_KEEP[g], rem_budget);
                if (keep_lim == 0) {
                    cur.clear();
                    break;
                }

                if (cur.size() > keep_lim) {
                    // Partition: keep up to 220 prio==2, up to 140 prio==1, rest smallest prio==0.
                    std::vector<LayerItem> kept;
                    kept.reserve(keep_lim);
                    size_t cnt_p2 = 0, cnt_p1 = 0;
                    const size_t cap_p2 = std::min<size_t>(keep_lim / 2 + 40, 240);
                    const size_t cap_p1 = std::min<size_t>(keep_lim / 3, 140);
                    for (const auto& it : cur) {
                        if (it.prio == 2 && cnt_p2 < cap_p2 && kept.size() < keep_lim) {
                            kept.push_back(it);
                            ++cnt_p2;
                        }
                    }
                    for (const auto& it : cur) {
                        if (it.prio == 1 && cnt_p1 < cap_p1 && kept.size() < keep_lim) {
                            kept.push_back(it);
                            ++cnt_p1;
                        }
                    }
                    // Fill remainder with smallest values not yet in kept (cur is already sorted by val asc!).
                    for (const auto& it : cur) {
                        if (kept.size() >= keep_lim) break;
                        if (it.prio == 0) {
                            kept.push_back(it);
                        }
                    }
                    // If still room (e.g., few prio==0), take remaining prio 1/2 items.
                    if (kept.size() < keep_lim) {
                        size_t skipped_p2 = 0, skipped_p1 = 0;
                        for (const auto& it : cur) {
                            if (kept.size() >= keep_lim) break;
                            if (it.prio == 2) {
                                if (skipped_p2 < cnt_p2) {
                                    ++skipped_p2;
                                    continue;
                                }
                                kept.push_back(it);
                            } else if (it.prio == 1) {
                                if (skipped_p1 < cnt_p1) {
                                    ++skipped_p1;
                                    continue;
                                }
                                kept.push_back(it);
                            }
                        }
                    }
                    std::sort(kept.begin(), kept.end(), [](const LayerItem& a, const LayerItem& b) {
                        return a.val < b.val;
                    });
                    cur = std::move(kept);
                }

                for (const auto& it : cur) {
                    expanded_set.insert(it.val);
                    stored.push_back(it.nid);
                }
            }

            // Terminal R3 / R4 checks on top smallest nodes of layer g > 0 to tighten cur_best_cost[ti].
            if (g > 0 && g + 3 < best_c) {
                const size_t n_r3 = std::min<size_t>(cur.size(), (g <= 2) ? 20 : 10);
                for (size_t i = 0; i < n_r3 && g + 3 < best_c; ++i) {
                    if (check_r3_v2c(cur[i].val).found) {
                        best_c = g + 3;
                        hit_any_terminal = true;
                        max_bwd = std::min(max_bwd, std::max(0, best_c - 2));
                        break;
                    }
                }
                if (g <= 2 && g + 3 < best_c) {
                    const size_t n_r1r1 = std::min<size_t>(cur.size(), 6);
                    for (size_t i = 0; i < n_r1r1 && g + 3 < best_c; ++i) {
                        if (check_r3_r1r1(cur[i].val).found) {
                            best_c = g + 3;
                            hit_any_terminal = true;
                            max_bwd = std::min(max_bwd, std::max(0, best_c - 2));
                            break;
                        }
                    }
                }
            }
            if (g > 0 && g <= 2 && g + 4 < best_c) {
                const size_t n_r4 = std::min<size_t>(cur.size(), 6);
                for (size_t i = 0; i < n_r4 && g + 4 < best_c; ++i) {
                    const i64 xv = cur[i].val;
                    const i64 v1_lim = std::max<i64>(10000000LL, (xv < (1LL << 58)) ? (xv * 8) : vl);
                    if (check_r4(xv, v1_lim).found) {
                        best_c = g + 4;
                        hit_any_terminal = true;
                        max_bwd = std::min(max_bwd, std::max(0, best_c - 2));
                        break;
                    }
                }
            }

            // Do not expand past max_bwd - 1!
            if (g >= max_bwd || stored.size() >= MAX_TOTAL_STORED) continue;

            const int g1 = g + 1;
            const int g2 = g + 2;
            const int g3 = g + 3;
            const bool is_root_layer = (g == 0);

            // Top M in R1 jumps:
            // - At g == 0 (root T): scan ALL M in R1 >= 2 for exact x = q * M (2-op) and
            //   x = q * M +- r (3-op, r in V)! Catches shared hubs with multipliers in R1!
            // - At g == 1, 2: scan top large M in R1 >= 16 on top smallest nodes when x is large.
            if (!r1_ge2_desc.empty() && g <= 2 && g2 <= max_bwd) {
                const size_t jump_lim = (g == 0) ? 1 : ((g == 1) ? 18 : 10);
                const size_t n_jump = std::min<size_t>(cur.size(), jump_lim);
                const auto& m_list = (g == 0) ? r1_ge2_desc : r1_ge16_desc;

                for (size_t ci = 0; ci < n_jump; ++ci) {
                    const i64 x = cur[ci].val;
                    const int32_t nid = cur[ci].nid;
                    if (x < 16) continue;
                    if (g > 0 && x < 1000LL) continue;

                    size_t lo = 0, hi = m_list.size();
                    while (lo < hi) {
                        size_t mid = (lo + hi) >> 1;
                        if (r1_vals[m_list[mid]] > x) lo = mid + 1;
                        else hi = mid;
                    }

                    const i64 min_M = (g == 0) ? 2 : ((x > 1000000LL) ? 64 : 16);
                    const bool do_r1m_v = (g3 <= max_bwd);
                    size_t scanned = 0;
                    const size_t max_scan = (g == 0) ? m_list.size() : 320;

                    for (size_t mp = lo; mp < m_list.size() && scanned < max_scan; ++mp, ++scanned) {
                        const uint16_t mi = m_list[mp];
                        const i64 M = r1_vals[mi];
                        if (M < min_M) break;

                        i64 q, rem;
                        r1_fast[mi].divmod(x, q, rem);

                        if (rem == 0) {
                            if (q >= 1 && q < x) {
                                push_bwd(g2, q, nid, 0, mi, STEP_R1M_EXACT, is_root_layer);
                            }
                            continue;
                        }
                        if (do_r1m_v) {
                            if (q >= 1 && q < x && rem <= d_max) {
                                if (const uint8_t* pr = pool_map.find(rem)) {
                                    push_bwd(g3, q, nid, *pr, mi, STEP_R1M_V_PLUS, is_root_layer);
                                }
                            }
                            const i64 nrem = M - rem;
                            const i64 qp1 = q + 1;
                            if (qp1 < x && nrem <= d_max &&
                                static_cast<i128>(x) + static_cast<i128>(nrem) <= vl128) {
                                if (const uint8_t* pr = pool_map.find(nrem)) {
                                    push_bwd(g3, qp1, nid, *pr, mi, STEP_R1M_V_MINUS, is_root_layer);
                                }
                            }
                        }
                    }
                }
            }

            // Expand nodes in layer `g` via 1-op, 2-op (TwoOp), and 3-op (ThreeOp) backward steps.
            const size_t n_cur = cur.size();
            const size_t n_2op = std::min(n_cur, LAYER_EXP_2OP[g]);
            const size_t n_3op = std::min(n_cur, LAYER_EXP_3OP[g]);

            for (size_t ci = 0; ci < n_cur; ++ci) {
                const i64 x = cur[ci].val;
                const int32_t nid = cur[ci].nid;
                // Don't waste time expanding R1 terminal nodes unless g == 0.
                if (g > 0 && cur[ci].prio == 1 && x <= r1_max && r1_find_fast(x) != nullptr) {
                    continue;
                }

                const bool do_2op = (g2 <= max_bwd) && (ci < n_2op);
                const bool do_3op = (g3 <= max_bwd) && (ci < n_3op);

                for (int idx_m = static_cast<int>(sorted_m_ge2_slots.size()) - 1; idx_m >= 0; --idx_m) {
                    const uint8_t mi = sorted_m_ge2_slots[static_cast<size_t>(idx_m)];
                    const i64 m = pvals[mi];
                    const uint8_t mreg = pregs[mi];
                    i64 q_exact, rem;
                    pfast[mi].divmod(x, q_exact, rem);

                    // 1-op exact x / m
                    if (rem == 0 && q_exact >= 1 && g1 <= max_bwd) {
                        push_bwd(g1, q_exact, nid, 0, mreg, STEP_DIV_M, is_root_layer);
                    }

                    // 2-op: x = q * m +- r (m, r in V)
                    if (do_2op && g2 <= max_bwd) {
                        if (x > m) {
                            u64 rmask = two_plus[mi].find_mask(rem);
                            while (rmask) {
                                int ri = __builtin_ctzll(rmask);
                                rmask &= rmask - 1;
                                i64 r = pvals[ri];
                                if (x > r) {
                                    i64 q, rr;
                                    pfast[mi].divmod(x - r, q, rr);
                                    if (q >= 1 && q < x) {
                                        push_bwd(g2, q, nid, pregs[ri], mreg, STEP_2OP_PLUS, is_root_layer);
                                    }
                                }
                            }
                        }
                        {
                            u64 rmask = two_minus[mi].find_mask(rem);
                            while (rmask) {
                                int ri = __builtin_ctzll(rmask);
                                rmask &= rmask - 1;
                                i64 r = pvals[ri];
                                if (static_cast<i128>(x) + static_cast<i128>(r) <= vl128) {
                                    i64 q, rr;
                                    pfast[mi].divmod(x + r, q, rr);
                                    if (q >= 1 && q < x) {
                                        push_bwd(g2, q, nid, pregs[ri], mreg, STEP_2OP_MINUS, is_root_layer);
                                    }
                                }
                            }
                        }
                    }

                    // 3-op: x = q * m +- v1 (m in V, m >= 8, v1 in R1 via ThreeOp buckets)
                    if (do_3op && m >= 8 && m <= MEDIUM_ANCHOR_MAX && g3 <= max_bwd) {
                        if (x > m) {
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
                                            push_bwd(g3, q, nid, vi, mreg, STEP_3OP_PLUS, is_root_layer);
                                        }
                                    }
                                }
                            }
                        }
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
                                        push_bwd(g3, q, nid, vi, mreg, STEP_3OP_MINUS, is_root_layer);
                                    }
                                }
                            }
                        }
                    }
                }

                // Remaining 1-op steps: half, exact isqrt(x), x * d <= vl (2 <= d <= 32), x +- r.
                if (g1 <= max_bwd) {
                    if (!has_two_in_pool && (x & 1LL) == 0 && x >= 2) {
                        push_bwd(g1, x >> 1, nid, 0, 0, STEP_HALF, is_root_layer);
                    }
                    if (x >= 4) {
                        i64 sr = exact_isqrt(x);
                        if (static_cast<i128>(sr) * sr == static_cast<i128>(x)) {
                            push_bwd(g1, sr, nid, 0, 0, STEP_SQRT, is_root_layer);
                        }
                    }
                    if (!sorted_small_d_slots.empty() && (g == 0 || (g <= 2 && ci < 80) || x <= 10000000LL)) {
                        const size_t max_small = std::min<size_t>(sorted_small_d_slots.size(), 8);
                        for (size_t di = 0; di < max_small; ++di) {
                            uint8_t dsl = sorted_small_d_slots[di];
                            i64 d = pvals[dsl];
                            i128 xd = static_cast<i128>(x) * static_cast<i128>(d);
                            if (xd > vl128) break;
                            push_bwd(g1, static_cast<i64>(xd), nid, 0, pregs[dsl], STEP_MUL_D, is_root_layer);
                        }
                    }
                    if (g == 0 || (g == 1 && ci < 120) || x <= 10000000LL) {
                        for (uint8_t ri : sorted_all_slots) {
                            const i64 r = pvals[ri];
                            const uint8_t rreg = pregs[ri];
                            if (x > r) {
                                push_bwd(g1, x - r, nid, rreg, 0, STEP_SUB_R, is_root_layer);
                            } else if (r > x && (r - x) < x) {
                                push_bwd(g1, r - x, nid, rreg, 0, STEP_RSUB, is_root_layer);
                            }
                            if (static_cast<i128>(x) + static_cast<i128>(r) <= vl128) {
                                push_bwd(g1, x + r, nid, rreg, 0, STEP_ADD_R, is_root_layer);
                            }
                        }
                    }
                }
            }
        }

        // Use fast estimated bound when depth-7 didn't hit a terminal; exact verification
        // runs on-demand ONLY for targets that participate in top candidate hubs!
        if (!hit_any_terminal) {
            int est_c = quick_est_build_cost(T) + 2;
            if (est_c < best_c) best_c = est_c;
        }

        cur_best_cost[ti] = best_c;
    }

    // Add direct target-to-target R1/R2 offset & small-multiplier links into `hub_table`
    // (catches close clusters like T2 = T1 + v1 or T2 = q*T1 +- v1 in microseconds!).
    void add_direct_target_pair_links(const std::vector<i64>& uncovered_sorted,
                                      const std::vector<uint8_t>& covered) {
        const size_t M = uncovered_sorted.size();
        const i128 vl128 = static_cast<i128>(vl);
        for (size_t i = 0; i < M; ++i) {
            if (covered[i]) continue;
            const i64 Ti = uncovered_sorted[i];
            auto& nodes_i = bwd_nodes[i];
            for (size_t j = 0; j < M; ++j) {
                if (i == j || covered[j]) continue;
                const i64 Tj = uncovered_sorted[j];

                // (1) Ti = Tj +- delta (delta in R1 or R2)
                {
                    bool sub_d = (Tj > Ti);
                    i64 diff = sub_d ? (Tj - Ti) : (Ti - Tj);
                    if (diff > 0) {
                        if (diff <= r1_max) {
                            if (const uint16_t* r1p = r1_find_fast(diff)) {
                                int32_t nid = static_cast<int32_t>(nodes_i.size());
                                nodes_i.push_back({Tj, 0, *r1p, 0,
                                                   static_cast<uint8_t>(sub_d ? STEP_R1_SUB : STEP_R1_ADD), 2});
                                hub_table.add_hit(Tj, static_cast<uint8_t>(i), 2, nid, false);
                                continue;
                            }
                        }
                        uint32_t rec = 0;
                        if (diff <= r2_table.max_val && r2_table.find(diff, rec)) {
                            int32_t nid = static_cast<int32_t>(nodes_i.size());
                            nodes_i.push_back({Tj, 0, rec, 0,
                                               static_cast<uint8_t>(sub_d ? STEP_R2_SUB : STEP_R2_ADD), 3});
                            hub_table.add_hit(Tj, static_cast<uint8_t>(i), 3, nid, false);
                            continue;
                        }
                    }
                }

                // (2) Ti = q * Tj +- v1 (q == 2 or q in V, v1 in R1)
                if (Tj >= 2 && Ti >= Tj && static_cast<i128>(Tj) * 2 <= vl128) {
                    i64 q0 = (Ti + Tj / 2) / Tj;
                    if (q0 >= 2) {
                        for (i64 q = std::max<i64>(2, q0 - 1); q <= q0 + 1; ++q) {
                            i128 b128 = static_cast<i128>(q) * Tj;
                            if (b128 > vl128) continue;
                            i64 base = static_cast<i64>(b128);
                            bool sub_d = (base > Ti);
                            i64 diff = sub_d ? (base - Ti) : (Ti - base);
                            if (diff == 0 || diff > r1_max) continue;
                            const uint16_t* r1p = r1_find_fast(diff);
                            if (!r1p) continue;
                            if (q == 2) {
                                int32_t nid = static_cast<int32_t>(nodes_i.size());
                                nodes_i.push_back({Tj, 0, *r1p, 0,
                                                   static_cast<uint8_t>(sub_d ? STEP_2X_R1_SUB : STEP_2X_R1_ADD), 3});
                                hub_table.add_hit(Tj, static_cast<uint8_t>(i), 3, nid, false);
                                break;
                            } else if (q <= d_max) {
                                if (const uint8_t* pr = pool_map.find(q)) {
                                    int32_t nid = static_cast<int32_t>(nodes_i.size());
                                    nodes_i.push_back({Tj, 0, *r1p, *pr,
                                                       static_cast<uint8_t>(sub_d ? STEP_MX_R1_SUB : STEP_MX_R1_ADD), 3});
                                    hub_table.add_hit(Tj, static_cast<uint8_t>(i), 3, nid, false);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ---------- Single-Target Fallback Helpers (beam + pool-node relations + near-square) ----------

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
                                const std::vector<Instr>& ops, i64 expected_val,
                                uint8_t expected_reg = INVALID_REG) const {
        if (ops.empty()) return false;
        i64 r[64];
        uint8_t d[64];
        std::memcpy(r, sim_regs, sizeof(r));
        std::memcpy(d, sim_def, sizeof(d));
        const i128 vl128 = static_cast<i128>(vl);
        i64 last = 0;
        for (const auto& ins : ops) {
            if (ins.op > 3 || ins.i >= puzzle.registers || ins.j >= puzzle.registers ||
                ins.d >= puzzle.registers) {
                return false;
            }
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
        if (expected_reg != INVALID_REG) {
            return d[expected_reg] && r[expected_reg] == expected_val;
        }
        return last == expected_val;
    }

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

        auto append_delta_to_s1 = [&](std::vector<Instr>& seq) -> bool {
            if (delta == 0) {
                seq.back().d = s0;
                return true;
            }
            if (!sr_del.found) return false;
            if (sr_del.cost == 0) {
                seq.push_back({off_op, s1, sr_del.pool_reg, s0});
                return true;
            }
            if (!ops_use_reg(sr_del.ops, s1)) {
                seq.insert(seq.end(), sr_del.ops.begin(), sr_del.ops.end());
                seq.push_back({off_op, s1, s0, s0});
                return true;
            }
            return false;
        };

        auto apply_val_to_s1 = [&](std::vector<Instr>& seq, uint8_t op, i64 val,
                                   const SearchResult& sr_v) -> bool {
            if (op == OP_MUL && val == 2) {
                seq.push_back({OP_ADD, s1, s1, s1});
                return true;
            }
            if (!sr_v.found) return false;
            if (sr_v.cost == 0) {
                seq.push_back({op, s1, sr_v.pool_reg, s1});
                return true;
            }
            if (!ops_use_reg(sr_v.ops, s1)) {
                seq.insert(seq.end(), sr_v.ops.begin(), sr_v.ops.end());
                seq.push_back({op, s1, s0, s1});
                return true;
            }
            return false;
        };

        // Order B (divide-first)
        {
            std::vector<Instr> seq;
            bool ok = false;
            if (sr_d.found) {
                if (sr_d.cost == 0) {
                    seq.push_back({OP_DIV, p_reg, sr_d.pool_reg, s1});
                    ok = true;
                } else {
                    seq = sr_d.ops;
                    seq.push_back({OP_DIV, p_reg, s0, s1});
                    ok = true;
                }
            }
            if (ok && apply_val_to_s1(seq, OP_MUL, p, sr_p) && append_delta_to_s1(seq)) {
                out = std::move(seq);
                return true;
            }
            if (delta == 0 && sr_d.found && sr_d.cost <= 1 && sr_p.found && sr_p.cost >= 1) {
                seq = sr_p.ops;
                if (sr_d.cost == 0) {
                    seq.push_back({OP_DIV, p_reg, sr_d.pool_reg, s1});
                } else {
                    Instr di = sr_d.ops[0];
                    di.d = s1;
                    seq.push_back(di);
                    seq.push_back({OP_DIV, p_reg, s1, s1});
                }
                seq.push_back({OP_MUL, s1, s0, s0});
                out = std::move(seq);
                return true;
            }
            if (delta > 0 && sr_del.found && sr_d.found && sr_d.cost <= 1 &&
                (p == 2 || (sr_p.found && sr_p.cost == 0))) {
                seq = sr_del.ops;
                if (sr_d.cost == 0) {
                    seq.push_back({OP_DIV, p_reg, sr_d.pool_reg, s1});
                } else {
                    Instr di = sr_d.ops[0];
                    di.d = s1;
                    seq.push_back(di);
                    seq.push_back({OP_DIV, p_reg, s1, s1});
                }
                if (p == 2) seq.push_back({OP_ADD, s1, s1, s1});
                else seq.push_back({OP_MUL, s1, sr_p.pool_reg, s1});
                seq.push_back({off_op, s1, s0, s0});
                out = std::move(seq);
                return true;
            }
        }

        // Order A (multiply-first)
        if (ok_a) {
            std::vector<Instr> seq;
            bool ok = false;
            if (p == 2) {
                seq.push_back({OP_ADD, p_reg, p_reg, s1});
                ok = true;
            } else if (sr_p.found) {
                if (sr_p.cost == 0) {
                    seq.push_back({OP_MUL, p_reg, sr_p.pool_reg, s1});
                    ok = true;
                } else {
                    seq = sr_p.ops;
                    seq.push_back({OP_MUL, p_reg, s0, s1});
                    ok = true;
                }
            }
            if (ok && apply_val_to_s1(seq, OP_DIV, d, sr_d) && append_delta_to_s1(seq)) {
                out = std::move(seq);
                return true;
            }
            if (delta == 0 && sr_d.found && sr_d.cost >= 1 &&
                (p == 2 || (sr_p.found && sr_p.cost <= 1))) {
                seq = sr_d.ops;
                if (p == 2) {
                    seq.push_back({OP_ADD, p_reg, p_reg, s1});
                } else if (sr_p.cost == 0) {
                    seq.push_back({OP_MUL, p_reg, sr_p.pool_reg, s1});
                } else {
                    Instr pi = sr_p.ops[0];
                    pi.d = s1;
                    seq.push_back(pi);
                    seq.push_back({OP_MUL, p_reg, s1, s1});
                }
                seq.push_back({OP_DIV, s1, s0, s0});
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
                    if (p0 < 2 || fast_gcd(p0, d) != 1) continue;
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

        // 1. Direct backward beam search on T
        SearchResult direct = search(T, max_cost, beam_w, true);
        if (direct.found) {
            if (direct.cost == 0) return {};
            accept_if_better(std::move(direct.ops));
            if (best_cost <= 2) return best_ops;
        }

        // 2. Direct Pool-Node Relation Linking + Pairwise (P1 op P2) +- delta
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
                        SearchResult sd = search(delta, c2, -1, false);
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
                            SearchResult sq = (q == 2) ? SearchResult{} : search(q, qc, -1, false);
                            SearchResult sd = (delta == 0) ? SearchResult{} : search(delta, dc, -1, false);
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
                            SearchResult sf = search(d, dc_div, -1, false);
                            SearchResult sd = (delta == 0) ? SearchResult{} : search(delta, dc_off, -1, false);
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
                (p_is_target[sl] || p_is_hub[sl] || P > 10000LL ||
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
                                SearchResult sp = (p == 2) ? SearchResult{} : search(p, pc, -1, false);
                                SearchResult sd_div = search(d, dc_div, -1, false);
                                SearchResult s_off =
                                    (delta == 0) ? SearchResult{} : search(delta, oc, -1, false);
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
                    SearchResult sd = search(c.delta, bud, sub_bw, false);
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
                    SearchResult sd = search(c.delta, bud, sub_bw, false);
                    if (sd.found && sd.cost + 2 < best_cost) {
                        std::vector<Instr> seq;
                        if (sd.cost == 0) {
                            emit_r1(c.r1_idx, s0, seq);
                            seq.push_back({c.sub_d ? OP_SUB : OP_ADD, s0, sd.pool_reg, s0});
                        } else {
                            seq = std::move(sd.ops);
                            emit_r1(c.r1_idx, s1, seq);
                            seq.push_back({c.sub_d ? OP_SUB : OP_ADD, s1, s0, s0});
                        }
                        accept_if_better(std::move(seq));
                    }
                } else if (c.kind == REL_MUL) {
                    SearchResult sq;
                    int base_ops = 1;
                    if (c.p1 != 2) {
                        int qb = std::min(max_cost, best_cost - (c.delta > 0 ? 3 : 2));
                        if (qb < 0) continue;
                        sq = search(c.p1, qb, sub_bw, false);
                        if (!sq.found) continue;
                        base_ops = sq.cost + 1;
                    }
                    SearchResult sd;
                    if (c.delta > 0) {
                        int db = std::min(max_cost, best_cost - base_ops - 2);
                        if (db < 0) continue;
                        sd = search(c.delta, db, sub_bw, false);
                        if (!sd.found) continue;
                    }
                    std::vector<Instr> seq;
                    if (try_emit_scale_delta(c.p_reg, false, c.p1, sq, c.delta, c.sub_d, sd, seq)) {
                        accept_if_better(std::move(seq));
                    }
                } else if (c.kind == REL_DIV) {
                    int db_div = std::min(max_cost, best_cost - (c.delta > 0 ? 3 : 2));
                    if (db_div < 0) continue;
                    SearchResult sf = search(c.p2, db_div, sub_bw, false);
                    if (!sf.found) continue;
                    int base_ops = sf.cost + 1;
                    SearchResult sd;
                    if (c.delta > 0) {
                        int db = std::min(max_cost, best_cost - base_ops - 2);
                        if (db < 0) continue;
                        sd = search(c.delta, db, sub_bw, false);
                        if (!sd.found) continue;
                    }
                    std::vector<Instr> seq;
                    if (try_emit_scale_delta(c.p_reg, true, c.p2, sf, c.delta, c.sub_d, sd, seq)) {
                        accept_if_better(std::move(seq));
                    }
                } else if (c.kind == REL_RAT) {
                    int db_div = std::min(max_cost, best_cost - (c.delta > 0 ? 4 : 3));
                    if (db_div < 0) continue;
                    SearchResult sd_div = search(c.p2, db_div, sub_bw, false);
                    if (!sd_div.found) continue;
                    SearchResult sp;
                    int p_ops = 1;
                    if (c.p1 != 2) {
                        int pb = std::min(max_cost, best_cost - (sd_div.cost + 1) - (c.delta > 0 ? 3 : 2));
                        if (pb < 0) continue;
                        sp = search(c.p1, pb, sub_bw, false);
                        if (!sp.found) continue;
                        p_ops = sp.cost + 1;
                    }
                    SearchResult s_off;
                    if (c.delta > 0) {
                        int ob = std::min(max_cost, best_cost - (sd_div.cost + 1) - p_ops - 2);
                        if (ob < 0) continue;
                        s_off = search(c.delta, ob, sub_bw, false);
                        if (!s_off.found) continue;
                    }
                    std::vector<Instr> seq;
                    if (try_emit_rational(c.p_reg, c.P, c.p1, sp, c.p2, sd_div, c.delta, c.sub_d, s_off, seq)) {
                        accept_if_better(std::move(seq));
                    }
                }
            }
        }

        // 3. Near-square shortcut: T = sr^2 +- delta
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
                SearchResult sd;
                if (delta > 0) {
                    int dc = fast_cost_le2(delta);
                    if (dc > 2) continue;
                    if (dc == 2) {
                        if (!r2_table.find(delta, d_r2_rec)) continue;
                        d_ops = 3;
                    } else {
                        sd = search(delta, dc, -1, false);
                        if (!sd.found) continue;
                        d_ops = sd.cost + 1;
                    }
                }
                int rb = std::min(max_cost, best_cost - 2 - d_ops);
                if (rb < 0) continue;
                SearchResult srr = search(r, rb, std::min(beam_w, 140), false);
                if (!srr.found || srr.cost + 1 + d_ops >= best_cost) continue;

                std::vector<Instr> seq;
                if (srr.cost == 0) {
                    seq.push_back({OP_MUL, srr.pool_reg, srr.pool_reg, s0});
                } else {
                    seq = std::move(srr.ops);
                    seq.push_back({OP_MUL, s0, s0, s0});
                }
                if (delta > 0) {
                    if (d_ops == 3) {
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

    int choose_victim_slot(bool inserting_is_target, bool inserting_is_hub, i64 inserting_val,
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
        const bool ins_important = inserting_is_target || inserting_is_hub;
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
            const bool sl_hub = (p_is_hub[sl] != 0);

            if (!ins_important) {
                if (sl_med || sl_hub) continue;
                if (sl_tgt && n_large_repl <= min_large_cache) continue;
            }

            int64_t keep_score = 0;
            if (!sl_med && !sl_tgt && !sl_hub) {
                keep_score += 0;
            } else if (!sl_med && sl_tgt && !sl_hub) {
                keep_score += (n_large_repl >= min_large_cache) ? 400 : 1200;
            } else if (sl_med && !sl_tgt && !sl_hub) {
                keep_score += (n_med_total > max_med_quota) ? 600 : 1400;
            } else if (sl_med && sl_tgt && !sl_hub) {
                keep_score += (n_med_total > max_med_quota) ? 800 : 1700;
            } else {
                keep_score += 1000;
            }

            if (sl_med) {
                int b = std::min(23, bitlen64(P));
                if (med_bucket_cnt[b] <= 1) keep_score += 500;
                keep_score += static_cast<int64_t>(std::min<uint32_t>(p_use_count[sl], 20)) * 60;
            }

            int hub_hits_rem = 0;
            for (i64 T : remaining_targets) {
                i64 diff = (T > P) ? (T - P) : (P - T);
                if (diff <= 1000000LL) keep_score += 700;
                if (P >= 16 && T >= P) {
                    i64 q, rem;
                    pfast[sl].divmod(T, q, rem);
                    i64 err = std::min(rem, P - rem);
                    if (err == 0) {
                        keep_score += 800;
                        ++hub_hits_rem;
                    } else if (err <= std::min<i64>(2000LL, P / 200)) {
                        keep_score += 550;
                        ++hub_hits_rem;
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
            if (sl_hub && hub_hits_rem > 0) {
                keep_score += 3000 + static_cast<int64_t>(hub_hits_rem) * 800;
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

    // Synthesize a single target `val`, harvest useful intermediates into pool (or evict low-utility
    // non-seed entries if full), and refresh V/R1/R2/TwoOp/ThreeOp.
    bool synthesize_single_and_commit(i64 val,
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
            i64 a = sim_regs[ins.i], b = sim_regs[ins.j];
            i128 res = 0;
            if (ins.op == OP_ADD) res = static_cast<i128>(a) + b;
            else if (ins.op == OP_SUB) res = static_cast<i128>(a) - b;
            else if (ins.op == OP_MUL) res = static_cast<i128>(a) * b;
            else res = static_cast<i128>(a / b);
            i64 r = static_cast<i64>(res);
            sim_regs[ins.d] = r;
            sim_def[ins.d] = 1;
            mark_val(r);
            return r;
        };

        if (pool_map.find(val) != nullptr) {
            mark_val(val);
            return true;
        }

        std::vector<Instr> raw_ops = find_best_ops_for_target(val, sim_regs, sim_def);
        if (raw_ops.empty()) {
            mark_val(val);
            return true;
        }

        const size_t L = raw_ops.size();
        const size_t rem_after = (num_remaining > 0) ? (num_remaining - 1) : 0;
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
            i64 a = tmp_regs[ins.i], b = tmp_regs[ins.j];
            i128 res = 0;
            if (ins.op == OP_ADD) res = static_cast<i128>(a) + b;
            else if (ins.op == OP_SUB) res = static_cast<i128>(a) - b;
            else if (ins.op == OP_MUL) res = static_cast<i128>(a) * b;
            else res = static_cast<i128>(a / b);
            tmp_regs[ins.d] = static_cast<i64>(res);
            step_vals[k] = static_cast<i64>(res);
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
            const bool is_tgt = (k == L - 1) || is_uncovered_target(v);

            if (!free_pool_regs.empty()) {
                uint8_t new_r = free_pool_regs.back();
                free_pool_regs.pop_back();
                dest_reg[k] = new_r;
                harvested_vals.push_back(v);
                actions.push_back({k, v, true, new_r, -1, is_tgt, false});
            } else {
                int victim = choose_victim_slot(is_tgt, false, v, static_cast<int>(k),
                                                last_read_in_ops, slot_claimed, rem_targets);
                if (victim >= 0) {
                    slot_claimed[victim] = true;
                    uint8_t vr = pregs[victim];
                    dest_reg[k] = vr;
                    harvested_vals.push_back(v);
                    actions.push_back({k, v, false, vr, victim, is_tgt, false});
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

    // ---------- Main Joint Multi-Target Hub-Harvesting Solver Loop ----------

    std::vector<Instr> solve_hub_dag(const std::vector<i64>& uncovered_sorted, size_t cap_ops,
                                     bool grow_first, bool ascending_fallback = false) {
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

        auto is_uncovered_target = [&](i64 v) -> bool {
            auto it = std::lower_bound(uncovered_sorted.begin(), uncovered_sorted.end(), v);
            if (it != uncovered_sorted.end() && *it == v) {
                return !covered[static_cast<size_t>(it - uncovered_sorted.begin())];
            }
            return false;
        };

        auto sim_step = [&](const Instr& ins) -> i64 {
            i64 a = sim_regs[ins.i], b = sim_regs[ins.j];
            i128 res = 0;
            if (ins.op == OP_ADD) res = static_cast<i128>(a) + b;
            else if (ins.op == OP_SUB) res = static_cast<i128>(a) - b;
            else if (ins.op == OP_MUL) res = static_cast<i128>(a) * b;
            else res = static_cast<i128>(a / b);
            i64 r = static_cast<i64>(res);
            sim_regs[ins.d] = r;
            sim_def[ins.d] = 1;
            mark_val(r);
            return r;
        };

        for (const auto& ins : init_ops) {
            sim_step(ins);
        }

        const size_t dce_slack = (protected_count >= 24) ? 10 : 6;
        if (prog.size() + num_remaining >= cap_ops + dce_slack) return {};

        bwd_nodes.resize(M);
        bwd_stored_nids.resize(M);
        cur_best_cost.assign(M, max_cost);

        bool pool_dirty = true;
        int miss_streak = 0;
        int steps_since_expand = 0;

        while (num_remaining > 0) {
            if (prog.size() + num_remaining >= cap_ops + dce_slack) return {};

            // Only 1 uncovered target left -> no shared hub possible; solve directly!
            if (num_remaining == 1) {
                size_t last_ti = 0;
                while (last_ti < M && covered[last_ti]) ++last_ti;
                if (last_ti >= M) break;
                if (!synthesize_single_and_commit(uncovered_sorted[last_ti], uncovered_sorted,
                                                  covered, num_remaining, sim_regs, sim_def,
                                                  prog, cap_ops)) {
                    return {};
                }
                break;
            }

            // In grow_first mode, when the pool is still tiny (< 22) and there is a very cheap
            // uncovered target (<= 3 ops), harvest it first so V/R1/R2 grow at zero seed waste!
            if (grow_first && pvals.size() < 22 && !free_pool_regs.empty()) {
                size_t cheap_ti = M;
                int cheap_est = 35;  // <= ~3 ops
                for (size_t ti = 0; ti < M; ++ti) {
                    if (covered[ti]) continue;
                    int est = quick_estimate_cost(uncovered_sorted[ti]);
                    if (est < cheap_est) {
                        cheap_est = est;
                        cheap_ti = ti;
                        if (est <= 10) break;
                    }
                }
                if (cheap_ti < M) {
                    if (!synthesize_single_and_commit(uncovered_sorted[cheap_ti], uncovered_sorted,
                                                      covered, num_remaining, sim_regs, sim_def,
                                                      prog, cap_ops)) {
                        return {};
                    }
                    pool_dirty = true;
                    ++steps_since_expand;
                    continue;
                }
            }

            bool extracted_any_hub = false;
            const int expand_interval = (miss_streak == 0) ? 1 : ((miss_streak == 1) ? 2 : 3);
            const bool should_expand =
                pool_dirty && (steps_since_expand >= expand_interval || miss_streak == 0);

            if (should_expand) {
                steps_since_expand = 0;
                FlatValMap<uint8_t> uncov_target_map;
                uncov_target_map.init(num_remaining * 2 + 8);
                i64 min_uncov_val = std::numeric_limits<i64>::max();
                for (size_t ti = 0; ti < M; ++ti) {
                    if (!covered[ti]) {
                        uncov_target_map.insert_if_absent(uncovered_sorted[ti],
                                                          static_cast<uint8_t>(ti));
                        if (uncovered_sorted[ti] < min_uncov_val) {
                            min_uncov_val = uncovered_sorted[ti];
                        }
                    }
                }

                // 1. Joint multi-target wide backward expansion from EVERY uncovered target T_i.
                hub_table.clear();
                for (size_t ti = 0; ti < M; ++ti) {
                    if (covered[ti]) continue;
                    expand_target_backward(ti, uncovered_sorted[ti], uncov_target_map);

                    const auto& nodes = bwd_nodes[ti];
                    const auto& stored = bwd_stored_nids[ti];
                    for (int32_t nid : stored) {
                        const BeamNode& bn = nodes[static_cast<size_t>(nid)];
                        const i64 x = bn.val;
                        const bool is_self = (nid == 0);
                        if (!is_self) {
                            if (x <= d_max && pool_map.find(x) != nullptr) continue;
                            if (x < 16 && uncov_target_map.find(x) == nullptr) continue;
                        }
                        hub_table.add_hit(x, static_cast<uint8_t>(ti), bn.bwd_cost, nid, is_self);
                    }
                }

                // Direct target-to-target R1/R2 offset & small-scale links.
                add_direct_target_pair_links(uncovered_sorted, covered);

                // Per-phase fast bounded single-target cost verification cache.
                std::vector<uint8_t> target_cost_verified(M, 0);
                auto ensure_verified_target_cost = [&](size_t ti) {
                    if (target_cost_verified[ti] || covered[ti]) return;
                    target_cost_verified[ti] = 1;
                    if (cur_best_cost[ti] <= 2) return;
                    int ql = quick_direct_link_upper_bound(uncovered_sorted[ti]);
                    if (ql < cur_best_cost[ti]) cur_best_cost[ti] = ql;
                    if (cur_best_cost[ti] <= 3) return;
                    SearchResult sr = search(uncovered_sorted[ti], cur_best_cost[ti] - 1, 128, true);
                    if (sr.found && sr.cost < cur_best_cost[ti]) {
                        cur_best_cost[ti] = sr.cost;
                    }
                };

                // 2. Score shared candidate hubs by upper-bound potential gain (`pot_gain`).
                struct PotCand {
                    uint32_t slot_idx;
                    i64 H;
                    int pot_gain;
                    int raw_saving;
                    int16_t self_ti;
                    uint16_t hit_cnt;
                };
                std::vector<PotCand> pot_cands;
                pot_cands.reserve(hub_table.shared_slots.size());

                for (uint32_t sidx : hub_table.shared_slots) {
                    const auto& slot = hub_table.slots[sidx];
                    const i64 H = slot.key;
                    int raw_sav = 0;
                    int helped = 0;
                    for (uint32_t ei = slot.head; ei != HubCollisionTable::NULL_EDGE;
                         ei = hub_table.edges[ei].next) {
                        const auto& e = hub_table.edges[ei];
                        if (covered[e.ti]) continue;
                        int diff = cur_best_cost[e.ti] - static_cast<int>(e.bwd_cost);
                        if (diff > 0) {
                            raw_sav += diff;
                            ++helped;
                        }
                    }
                    if (helped < 2) continue;

                    int est_b = (slot.self_ti >= 0 && !covered[slot.self_ti])
                                    ? cur_best_cost[slot.self_ti]
                                    : quick_est_build_cost(H);
                    int pg = raw_sav - est_b;
                    if (pg >= 1) {
                        pot_cands.push_back({sidx, H, pg, raw_sav, slot.self_ti,
                                             static_cast<uint16_t>(helped)});
                    }
                }

                if (!pot_cands.empty()) {
                    const size_t top_n = std::min<size_t>(pot_cands.size(), 48);
                    std::partial_sort(pot_cands.begin(), pot_cands.begin() + top_n, pot_cands.end(),
                                      [](const PotCand& a, const PotCand& b) {
                                          if (a.pot_gain != b.pot_gain) return a.pot_gain > b.pot_gain;
                                          if (a.hit_cnt != b.hit_cnt) return a.hit_cnt > b.hit_cnt;
                                          return a.H < b.H;
                                      });

                    // 3. Compute build_cost(H) for top 48 candidate hubs from V_snap.
                    struct EvalHub {
                        i64 H;
                        int16_t self_ti;
                        int build_cost;
                        bool used;
                        bool refined;
                        std::vector<Instr> build_ops;
                        std::vector<HubCollisionTable::Edge> hits;
                    };
                    std::vector<EvalHub> eval_hubs;
                    eval_hubs.reserve(top_n);

                    bool snap_reg_mask[64];
                    std::memset(snap_reg_mask, 0, sizeof(snap_reg_mask));
                    for (uint8_t r : pregs) snap_reg_mask[r] = true;

                    for (size_t ci = 0; ci < top_n; ++ci) {
                        const PotCand& pc = pot_cands[ci];
                        const i64 H = pc.H;
                        const bool is_tgt_hub = (pc.self_ti >= 0 && !covered[pc.self_ti]);

                        int bud = is_tgt_hub ? std::min(max_cost, cur_best_cost[pc.self_ti])
                                             : std::min(max_cost, pc.raw_saving - 1);
                        if (bud < 1) continue;

                        SearchResult sr = search(H, bud, 64, false);
                        if (!sr.found || sr.cost <= 0 || sr.ops.empty()) continue;

                        if (is_tgt_hub && sr.cost < cur_best_cost[pc.self_ti]) {
                            cur_best_cost[pc.self_ti] = sr.cost;
                        }

                        EvalHub eh;
                        eh.H = H;
                        eh.self_ti = pc.self_ti;
                        eh.build_cost = sr.cost;
                        eh.used = false;
                        eh.refined = (sr.cost <= 3);
                        eh.build_ops = std::move(sr.ops);
                        const auto& slot = hub_table.slots[pc.slot_idx];
                        for (uint32_t ei = slot.head; ei != HubCollisionTable::NULL_EDGE;
                             ei = hub_table.edges[ei].next) {
                            eh.hits.push_back(hub_table.edges[ei]);
                        }
                        eval_hubs.push_back(std::move(eh));
                    }

                    // 4. Greedy profitable hub extraction (up to 6 hubs per phase) with
                    //    ZERO V_snap overwrites + ZERO-WASTE intermediate harvesting into free_pool_regs!
                    std::vector<HarvestAction> batch_new_slots;
                    std::unordered_map<i64, uint8_t> batch_staged_reg;
                    static constexpr int MAX_HUBS_PER_PHASE = 6;
                    int hubs_this_phase = 0;
                    int verify_attempts = 0;

                    auto ops_preserve_snap = [&](const std::vector<Instr>& ops,
                                                 uint8_t forbidden_reg) -> bool {
                        for (const auto& ins : ops) {
                            if (snap_reg_mask[ins.d]) return false;
                            if (forbidden_reg != INVALID_REG && ins.d == forbidden_reg) return false;
                        }
                        return true;
                    };

                    // Emit `raw_ops` (which produces `expected_val` into `s0` using V_snap + s0/s1),
                    // redirecting the final op into `final_dest` AND harvesting useful intermediate
                    // values into `free_pool_regs` at 0 extra ops while preserving V_snap & `forbidden_reg`!
                    auto emit_with_free_harvest = [&](const std::vector<Instr>& raw_ops,
                                                      i64 expected_val, uint8_t final_dest,
                                                      uint8_t forbidden_reg,
                                                      size_t keep_free_reserve) -> bool {
                        const size_t L = raw_ops.size();
                        if (L == 0) return false;

                        i64 tmp_r[64];
                        std::memcpy(tmp_r, sim_regs, sizeof(tmp_r));
                        std::vector<i64> step_vals(L, 0);
                        const i128 vl128 = static_cast<i128>(vl);
                        for (size_t k = 0; k < L; ++k) {
                            const Instr& ins = raw_ops[k];
                            i64 a = tmp_r[ins.i], b = tmp_r[ins.j];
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
                            tmp_r[ins.d] = static_cast<i64>(res);
                            step_vals[k] = static_cast<i64>(res);
                        }
                        if (step_vals[L - 1] != expected_val) return false;

                        std::vector<uint8_t> dest_reg(L);
                        for (size_t k = 0; k < L; ++k) dest_reg[k] = raw_ops[k].d;
                        dest_reg[L - 1] = final_dest;

                        std::vector<HarvestAction> local_acts;
                        std::vector<i64> local_vals;
                        auto have_val = [&](i64 v) -> bool {
                            if (v == expected_val) return true;
                            if (pool_map.find(v) != nullptr) return true;
                            if (batch_staged_reg.find(v) != batch_staged_reg.end()) return true;
                            for (i64 lv : local_vals)
                                if (lv == v) return true;
                            return false;
                        };

                        // Harvest uncovered target intermediates and medium anchors into free_pool_regs!
                        for (size_t k = 0; k + 1 < L; ++k) {
                            if (free_pool_regs.size() <= keep_free_reserve) break;
                            const i64 v = step_vals[k];
                            if (v < 2 || have_val(v)) continue;
                            const bool is_tgt = is_uncovered_target(v);
                            if (!is_tgt && v > MEDIUM_ANCHOR_MAX) continue;
                            uint8_t nr = free_pool_regs.back();
                            free_pool_regs.pop_back();
                            dest_reg[k] = nr;
                            local_vals.push_back(v);
                            local_acts.push_back({k, v, true, nr, -1, is_tgt, false});
                        }

                        if (!local_acts.empty()) {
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
                            bool ok = ops_preserve_snap(rewritten, forbidden_reg) &&
                                      validate_candidate_ops(sim_regs, sim_def, rewritten,
                                                             expected_val, final_dest);
                            if (ok) {
                                // Double-check every harvested register holds its exact value after rewritten!
                                i64 chk_r[64];
                                std::memcpy(chk_r, sim_regs, sizeof(chk_r));
                                for (const auto& ins : rewritten) {
                                    i64 a = chk_r[ins.i], b = chk_r[ins.j], rv = 0;
                                    if (ins.op == OP_ADD) rv = a + b;
                                    else if (ins.op == OP_SUB) rv = a - b;
                                    else if (ins.op == OP_MUL) rv = a * b;
                                    else rv = a / b;
                                    chk_r[ins.d] = rv;
                                }
                                for (const auto& act : local_acts) {
                                    if (chk_r[act.reg] != act.val) {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if (ok) {
                                for (const auto& ins : rewritten) {
                                    prog.push_back(ins);
                                    sim_step(ins);
                                }
                                for (const auto& act : local_acts) {
                                    batch_new_slots.push_back(act);
                                    batch_staged_reg[act.val] = act.reg;
                                }
                                return true;
                            }
                            // Roll back popped free regs on any rewrite mismatch and fall through.
                            for (auto it = local_acts.rbegin(); it != local_acts.rend(); ++it) {
                                free_pool_regs.push_back(it->reg);
                            }
                        }

                        std::vector<Instr> plain = raw_ops;
                        if (plain.empty()) return false;
                        plain.back().d = final_dest;
                        if (!ops_preserve_snap(plain, forbidden_reg) ||
                            !validate_candidate_ops(sim_regs, sim_def, plain, expected_val, final_dest)) {
                            return false;
                        }
                        for (const auto& ins : plain) {
                            prog.push_back(ins);
                            sim_step(ins);
                        }
                        return true;
                    };

                    while (hubs_this_phase < MAX_HUBS_PER_PHASE && num_remaining > 0 &&
                           verify_attempts < 12) {
                        if (prog.size() + num_remaining >= cap_ops + dce_slack) return {};

                        int best_hi = -1;
                        int best_gain = 0;
                        double best_score = -1e30;

                        for (size_t hi = 0; hi < eval_hubs.size(); ++hi) {
                            const auto& eh = eval_hubs[hi];
                            if (eh.used) continue;

                            const bool already_staged =
                                (batch_staged_reg.find(eh.H) != batch_staged_reg.end());
                            const int eff_build = already_staged ? 0 : eh.build_cost;

                            int raw_sav = 0;
                            int helped = 0;
                            for (const auto& e : eh.hits) {
                                if (covered[e.ti]) continue;
                                int diff = cur_best_cost[e.ti] - static_cast<int>(e.bwd_cost);
                                if (diff > 0) {
                                    raw_sav += diff;
                                    ++helped;
                                }
                            }
                            if (helped < 2) continue;
                            int ng = raw_sav - eff_build;
                            if (ng < 1) continue;

                            // In grow_first mode, avoid prematurely building giant expensive hubs
                            // on a small pool when much smaller targets haven't been harvested yet.
                            if (grow_first && pvals.size() < 28 && eff_build >= 6 &&
                                ng < eff_build && helped < 3 &&
                                static_cast<i128>(eh.H) > static_cast<i128>(min_uncov_val) * 16) {
                                continue;
                            }

                            double roi = static_cast<double>(ng) /
                                         static_cast<double>(std::max(1, eff_build));
                            double sc = static_cast<double>(ng) + roi * 1.5;
                            if (grow_first && eh.H <= std::max<i64>(MEDIUM_ANCHOR_MAX, min_uncov_val * 4)) {
                                sc += 2.0;
                            }
                            if (best_hi < 0 || sc > best_score ||
                                (sc == best_score && eh.H < eval_hubs[static_cast<size_t>(best_hi)].H)) {
                                best_hi = static_cast<int>(hi);
                                best_gain = ng;
                                best_score = sc;
                            }
                        }

                        if (best_hi < 0 || best_gain < 1) break;

                        auto& chosen = eval_hubs[static_cast<size_t>(best_hi)];

                        // On-demand exact verification of `cur_best_cost[ti]` for every target in S(chosen)
                        // AND full refinement of `chosen.build_ops` before committing!
                        bool any_cost_tightened = false;
                        if (!chosen.refined && batch_staged_reg.find(chosen.H) == batch_staged_reg.end()) {
                            chosen.refined = true;
                            SearchResult ref_sr = search(chosen.H, chosen.build_cost - 1, 160, true);
                            if (ref_sr.found && ref_sr.cost > 0 && ref_sr.cost < chosen.build_cost) {
                                chosen.build_cost = ref_sr.cost;
                                chosen.build_ops = std::move(ref_sr.ops);
                                if (chosen.self_ti >= 0 && chosen.build_cost < cur_best_cost[chosen.self_ti]) {
                                    cur_best_cost[chosen.self_ti] = chosen.build_cost;
                                }
                            }
                        }
                        for (const auto& e : chosen.hits) {
                            if (covered[e.ti]) continue;
                            if (!target_cost_verified[e.ti]) {
                                int old_c = cur_best_cost[e.ti];
                                ensure_verified_target_cost(e.ti);
                                if (cur_best_cost[e.ti] < old_c) any_cost_tightened = true;
                            }
                        }

                        const bool already_staged =
                            (batch_staged_reg.find(chosen.H) != batch_staged_reg.end());
                        const int eff_build = already_staged ? 0 : chosen.build_cost;
                        int exact_raw = 0;
                        int exact_helped = 0;
                        for (const auto& e : chosen.hits) {
                            if (covered[e.ti]) continue;
                            int diff = cur_best_cost[e.ti] - static_cast<int>(e.bwd_cost);
                            if (diff > 0) {
                                exact_raw += diff;
                                ++exact_helped;
                            }
                        }
                        const int min_gain_req = (grow_first && pvals.size() < 36) ? 2 : 1;
                        int exact_gain = exact_raw - eff_build;
                        if (exact_gain < min_gain_req || exact_helped < 2) {
                            ++verify_attempts;
                            if (!any_cost_tightened) chosen.used = true;
                            continue;
                        }
                        if (grow_first && pvals.size() < 28 && eff_build >= 6 &&
                            exact_gain < eff_build && exact_helped < 3 &&
                            static_cast<i128>(chosen.H) > static_cast<i128>(min_uncov_val) * 16) {
                            chosen.used = true;
                            continue;
                        }
                        if (any_cost_tightened) {
                            ++verify_attempts;
                            bool better_exists = false;
                            for (size_t hi = 0; hi < eval_hubs.size(); ++hi) {
                                if (static_cast<int>(hi) == best_hi || eval_hubs[hi].used) continue;
                                const auto& oh = eval_hubs[hi];
                                int ob = (batch_staged_reg.find(oh.H) != batch_staged_reg.end())
                                             ? 0
                                             : oh.build_cost;
                                int oraw = 0;
                                for (const auto& e : oh.hits) {
                                    if (!covered[e.ti]) {
                                        int d = cur_best_cost[e.ti] - static_cast<int>(e.bwd_cost);
                                        if (d > 0) oraw += d;
                                    }
                                }
                                if (oraw - ob > exact_gain) {
                                    better_exists = true;
                                    break;
                                }
                            }
                            if (better_exists) continue;
                        }

                        chosen.used = true;
                        best_gain = exact_gain;

                        // Stage H into reg_h (existing batch reg, free pool reg, or s2),
                        // harvesting medium intermediates of `ops_h` into free_pool_regs!
                        uint8_t reg_h = INVALID_REG;
                        bool popped_free_for_h = false;
                        auto it_staged = batch_staged_reg.find(chosen.H);
                        if (it_staged != batch_staged_reg.end()) {
                            reg_h = it_staged->second;
                        } else {
                            if (chosen.build_ops.empty()) continue;
                            if (!free_pool_regs.empty()) {
                                reg_h = free_pool_regs.back();
                                free_pool_regs.pop_back();
                                popped_free_for_h = true;
                            } else {
                                reg_h = s2;
                            }

                            if (!emit_with_free_harvest(chosen.build_ops, chosen.H, reg_h,
                                                        INVALID_REG, 2)) {
                                if (popped_free_for_h) free_pool_regs.push_back(reg_h);
                                continue;
                            }

                            if (popped_free_for_h) {
                                bool is_tgt = (chosen.self_ti >= 0);
                                batch_new_slots.push_back({0, chosen.H, true, reg_h, -1, is_tgt, true});
                                batch_staged_reg[chosen.H] = reg_h;
                            }
                        }

                        // Emit still-uncovered targets T_i in S(H) using ONLY read-only V_snap + reg_h + s0, s1!
                        // - If reg_h is a persistent pool reg (popped_free_for_h): emit tight derivations
                        //   (bwd_cost <= 3) right away, and leave long 5-7 op chains to benefit from the
                        //   immediately refreshed V + H + R1 + R2! (Ensure >= 2 targets covered if non-target H.)
                        // - If reg_h == s2 (full pool): emit ALL targets with bwd_cost < cur_best_cost[i]
                        //   before s2 is reused by the next hub in this batch!
                        std::vector<HubCollisionTable::Edge> sorted_hits = chosen.hits;
                        std::sort(sorted_hits.begin(), sorted_hits.end(),
                                  [](const HubCollisionTable::Edge& a, const HubCollisionTable::Edge& b) {
                                      return a.bwd_cost < b.bwd_cost;
                                  });

                        const bool is_persistent_pool_h = (reg_h != s2);
                        const uint8_t max_immediate_bwd = (pvals.size() >= 30) ? 4 : 3;

                        for (const auto& e : sorted_hits) {
                            if (covered[e.ti]) continue;
                            if (e.nid == 0) continue;
                            if (static_cast<int>(e.bwd_cost) >= cur_best_cost[e.ti]) continue;
                            if (is_persistent_pool_h && e.bwd_cost > max_immediate_bwd) {
                                continue;
                            }

                            const i64 Ti = uncovered_sorted[e.ti];
                            std::vector<Instr> ops_t;
                            if (!emit_bwd_chain(bwd_nodes[e.ti], e.nid, reg_h, ops_t) || ops_t.empty()) {
                                continue;
                            }

                            bool popped_free_for_t = false;
                            uint8_t dest_t = s0;
                            if (!free_pool_regs.empty() && pool_map.find(Ti) == nullptr &&
                                batch_staged_reg.find(Ti) == batch_staged_reg.end()) {
                                dest_t = free_pool_regs.back();
                                free_pool_regs.pop_back();
                                popped_free_for_t = true;
                            }

                            if (!emit_with_free_harvest(ops_t, Ti, dest_t, reg_h, 2)) {
                                if (popped_free_for_t) {
                                    free_pool_regs.push_back(dest_t);
                                    popped_free_for_t = false;
                                    dest_t = s0;
                                    if (!emit_with_free_harvest(ops_t, Ti, s0, reg_h, 4)) {
                                        continue;
                                    }
                                } else {
                                    continue;
                                }
                            }

                            if (popped_free_for_t) {
                                batch_new_slots.push_back({0, Ti, true, dest_t, -1, true, false});
                                batch_staged_reg[Ti] = dest_t;
                            }
                        }

                        ++hubs_this_phase;
                        ++hubs_extracted;
                        hub_net_saved += best_gain;
                        extracted_any_hub = true;

                        // If we staged new registers into the growing pool, commit & incrementally
                        // refresh R1/R2 immediately so subsequent hubs see the richer pool!
                        if (!batch_new_slots.empty()) {
                            break;
                        }
                    }

                    if (!batch_new_slots.empty() && num_remaining > 0) {
                        commit_harvest_batch(batch_new_slots);
                        pool_dirty = true;
                        miss_streak = 0;
                    } else if (extracted_any_hub) {
                        pool_dirty = false;
                        miss_streak = 0;
                    } else {
                        ++miss_streak;
                    }
                } else {
                    ++miss_streak;
                }
            }

            if (num_remaining == 0) break;

            if (extracted_any_hub && pool_dirty) {
                continue;
            }

            // Pick the next uncovered target T*, synthesize into pool (evicting only
            // low-utility non-seed entries if full), refresh R1/R2, and continue!
            size_t chosen_ti = M;
            if (ascending_fallback) {
                for (size_t ti = 0; ti < M; ++ti) {
                    if (!covered[ti]) {
                        chosen_ti = ti;
                        break;
                    }
                }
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
            }
            if (chosen_ti >= M) break;

            if (!synthesize_single_and_commit(uncovered_sorted[chosen_ti], uncovered_sorted,
                                              covered, num_remaining, sim_regs, sim_def,
                                              prog, cap_ops)) {
                return {};
            }
            pool_dirty = true;
            ++steps_since_expand;
        }

        return prog;
    }
};

static std::vector<Instr> solve_puzzle(const Puzzle& p) {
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

    // Always start with a guaranteed-valid baseline candidate (compacted by DCE).
    std::vector<Instr> best_prog = run_dce(p, solve_baseline_fallback(p, uncovered));
    bool has_best = verify_program(p, best_prog);

    // Exact tiny BFS for small puzzles (max_target <= 256, n_targets <= 8).
    if (p.value_limit <= 32 && uncovered.size() <= 8) {
        auto tiny_cand = solve_tiny_bfs_32(p, uncovered);
        if (!tiny_cand.empty()) {
            tiny_cand = run_dce(p, tiny_cand);
            if ((!has_best || tiny_cand.size() < best_prog.size()) && verify_program(p, tiny_cand)) {
                best_prog = std::move(tiny_cand);
                has_best = true;
            }
        }
    } else if (uncovered.back() <= 256 && uncovered.size() <= 8) {
        auto tiny_cand = solve_tiny_bfs_256(p, uncovered);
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
    const size_t M = uncovered.size();

    // Sweep K_seed in {12, 20, 28, 36} (plus K=6 for compact shared/multiplicative puzzles),
    // combining standard & anti-collision/odd-diverse seeds with scale-aware & pure hub-first modes.
    struct SeedCfg {
        int k_seed;
        i64 max_d;
        bool anti_collision;
        bool grow_first;
        bool asc_fallback;
    };
    std::vector<SeedCfg> raw_cfgs;
    raw_cfgs.push_back({12, std::min<i64>(p.value_limit, std::min<i64>(max_t, 200000LL)), false, true,  false});
    raw_cfgs.push_back({6,  std::min<i64>(p.value_limit, std::min<i64>(max_t, 15000LL)),  false, true,  true});
    raw_cfgs.push_back({12, std::min<i64>(p.value_limit, std::min<i64>(max_t, 200000LL)), true,  true,  true});
    raw_cfgs.push_back({20, std::min<i64>(p.value_limit, std::min<i64>(max_t, 600000LL)), false, false, false});
    if (M >= 6 && max_t >= 256) {
        raw_cfgs.push_back({28, std::min<i64>(p.value_limit, std::min<i64>(max_t, 1200000LL)), true, false, false});
    }
    if (M >= 12 && max_t >= 10000) {
        raw_cfgs.push_back({36, std::min<i64>(p.value_limit, std::min<i64>(max_t, 1800000LL)), true, false, false});
    }

    std::vector<SeedCfg> cfgs;
    for (const auto& rc : raw_cfgs) {
        int ck = std::max(min_K, std::min(max_K, rc.k_seed));
        i64 md = std::max<i64>(2, rc.max_d);
        bool dup = false;
        for (const auto& ex : cfgs) {
            if (ex.k_seed == ck && ex.max_d == md && ex.anti_collision == rc.anti_collision &&
                ex.grow_first == rc.grow_first && ex.asc_fallback == rc.asc_fallback) {
                dup = true;
                break;
            }
        }
        if (!dup) cfgs.push_back({ck, md, rc.anti_collision, rc.grow_first, rc.asc_fallback});
    }

    const int beam_w = 240;
    const int max_cost = 18;
    HubDagContext ctx(p, beam_w, max_cost, get_thread_r2_table(), get_thread_hub_table());

    int best_hubs = 0;
    int best_hub_saved = 0;

    for (const auto& cfg : cfgs) {
        int min_seed_ops = std::max(0, cfg.k_seed - static_cast<int>(sv_sorted.size()));
        if (has_best && static_cast<size_t>(min_seed_ops) + M >= best_prog.size() + 8) {
            continue;
        }
        if (!ctx.build_seed_dictionary(cfg.k_seed, cfg.max_d, uncovered, cfg.anti_collision)) {
            continue;
        }
        size_t cap_ops = has_best ? best_prog.size() : static_cast<size_t>(MAX_INSTRUCTIONS + 1);
        std::vector<Instr> cand = ctx.solve_hub_dag(uncovered, cap_ops, cfg.grow_first, cfg.asc_fallback);
        if (!cand.empty()) {
            cand = run_dce(p, cand);
            if ((!has_best || cand.size() < best_prog.size()) && verify_program(p, cand)) {
                best_prog = std::move(cand);
                has_best = true;
                best_hubs = ctx.hubs_extracted;
                best_hub_saved = ctx.hub_net_saved;
            }
        }
    }

    if (g_debug_stats) {
#ifdef _OPENMP
#pragma omp critical
#endif
        {
            std::cerr << "[hub_dag] " << p.id << " ops=" << best_prog.size()
                      << " hubs=" << best_hubs << " hub_saved=" << best_hub_saved << "\n";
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

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--debug") == 0) {
            g_debug_stats = true;
        }
    }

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
