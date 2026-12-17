// OpenMP-parallel C++17 Growing Register Pool + Backward Beam Search + Direct Relation Linking solver
// for Santa 2026 (Solver #3: cpp_growing_pool).
// Compiled with: g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/growing_pool_solver.cpp -o bin/growing_pool_solver.exe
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

static constexpr uint8_t OP_ADD = 0;
static constexpr uint8_t OP_SUB = 1;
static constexpr uint8_t OP_MUL = 2;
static constexpr uint8_t OP_DIV = 3;
static constexpr char OP_CHARS[4] = {'+', '-', '*', '/'};
static constexpr uint8_t REG_S1_SENTINEL = 0xFE;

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

// Generation-stamped hash set for O(1) clear between beam searches.
struct GenValSet {
    std::vector<i64> keys;
    std::vector<uint32_t> gens;
    size_t mask = 0;
    uint32_t cur_gen = 1;

    void init(size_t cap_pow2 = 32768) {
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

        // ["+",i,j,d] = 8 fixed chars + digits(i) + digits(j) + digits(d), plus comma for step > 0.
        exact_bytes += 8 + (step > 0 ? 1 : 0) + (ins.i >= 10 ? 2 : 1) + (ins.j >= 10 ? 2 : 1) +
                       (ins.d >= 10 ? 2 : 1);
    }
    if (exact_bytes > MAX_PROGRAM_BYTES) return false;
    return remaining == 0;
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

// Exact BFS over value-set bitmasks for tiny puzzles (value_limit <= 32, <= 6 uncovered targets).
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

// ---------- Incremental Tables for Growing Pool (|V| <= 46) ----------

struct R1Entry {
    uint8_t op;
    uint8_t ra;
    uint8_t rb;
};

struct R2Hit {
    bool found = false;
    uint16_t r1_idx = 0;
    uint8_t op2 = 0;
    uint8_t src_a = 0;
    uint8_t src_b = 0;
};

// Per-multiplier tiny bitmask residue table (128 slots per multiplier; |V| <= 46 < 64).
// Supports O(1) incremental insert and O(1) bit removal/update with zero sorting or heap allocs.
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

    inline void remove_bit(i64 rem, uint8_t ri) {
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(rem))) & MASK;
        while (slots[idx].used) {
            if (slots[idx].rem == rem) {
                slots[idx].r_mask &= ~(1ULL << ri);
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
    STEP_DIV_M,      // bwd: q = x / m;       fwd: s0 = src * m_reg            (1 op)
    STEP_MUL_D,      // bwd: q = x * d <= vl; fwd: s0 = src / d_reg            (1 op)
    STEP_SQRT,       // bwd: q = isqrt(x);    fwd: s0 = src * src              (1 op)
    STEP_HALF,       // bwd: q = x / 2;       fwd: s0 = src + src              (1 op)
    STEP_SUB_R,      // bwd: q = x - r;       fwd: s0 = src + r_reg            (1 op)
    STEP_ADD_R,      // bwd: q = x + r;       fwd: s0 = src - r_reg            (1 op)
    STEP_RSUB,       // bwd: q = r - x;       fwd: s0 = r_reg - src            (1 op)
    STEP_2OP_PLUS,   // bwd: q = (x - r)/m;   fwd: s0 = src*m; s0 = s0+r       (2 ops)
    STEP_2OP_MINUS,  // bwd: q = (x + r)/m;   fwd: s0 = src*m; s0 = s0-r       (2 ops)
    STEP_3OP_PLUS,   // bwd: q = (x - v)/m;   fwd: s1=v; s0=src*m; s0=s0+s1    (3 ops)
    STEP_3OP_MINUS   // bwd: q = (x + v)/m;   fwd: s1=v; s0=src*m; s0=s0-s1    (3 ops)
};

enum TermKind : uint8_t {
    TERM_NONE = 0,
    TERM_POOL,
    TERM_R1,
    TERM_R2
};

struct BeamNode {
    i64 val;
    int32_t parent;
    uint16_t aux_idx;  // r_reg for 1OP/2OP, three_r1_idx for 3OP
    uint8_t m_reg;     // m_reg for DIV_M/2OP/3OP, d_reg for MUL_D
    uint8_t kind;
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

// ---------- Growing Pool Context ----------

struct GrowingPoolContext {
    const Puzzle& puzzle;
    i64 vl;
    int beam_w;
    int max_cost;
    i64 max_plus_v = 10000000LL;

    int pool_cap = 46;
    int protected_count = 0;
    uint8_t s0 = 0;
    uint8_t s1 = 0;
    uint8_t one_reg = 0;
    bool has_two_in_pool = false;
    i64 d_max = 1;
    i64 med_d_max = 1;
    i64 r1_max = 0;
    i64 three_r1_max = 0;
    uint32_t clock_tick = 1;

    // Pool arrays indexed by slot 0..K-1 (K <= pool_cap <= 46).
    std::vector<i64> pvals;
    std::vector<uint8_t> pregs;
    std::vector<FastDiv> pfast;
    std::vector<uint8_t> p_is_target;
    std::vector<uint32_t> p_last_used;
    std::vector<uint32_t> p_use_count;
    int reg_to_slot[64];

    // Remaining unused pool registers (until pool reaches pool_cap).
    std::vector<uint8_t> free_pool_regs;

    // Sorted slot indices for fast early-exit and tightening.
    std::vector<uint8_t> sorted_all_slots;      // ascending by pvals[slot]
    std::vector<uint8_t> sorted_m_ge2_slots;    // pvals[slot] >= 2, ascending
    std::vector<uint8_t> sorted_small_d_slots;  // 2 <= pvals[slot] <= 64, ascending
    std::vector<uint8_t> three_m_slots;         // 16 <= pvals[slot] <= MEDIUM_ANCHOR_MAX

    // Fast lookup maps
    FlatValMap<uint8_t> pool_map;  // val -> reg
    FlatValMap<uint16_t> r1_map;   // val -> idx in r1_vals/r1_entries
    std::vector<i64> r1_vals;
    std::vector<R1Entry> r1_entries;
    // 16 KB L1-resident bloom filter for r1_map (131,072 bits -> ~1.9% FPR at 2,500 entries).
    static constexpr size_t R1_BLOOM_WORDS = 2048;
    static constexpr u64 R1_BLOOM_MASK = (R1_BLOOM_WORDS * 64ULL) - 1ULL;
    u64 r1_bloom[R1_BLOOM_WORDS];

    // Medium-only R1 list for ThreeOpTable (never invalidated by large-target cache rotation).
    FlatValMap<uint16_t> three_r1_map;
    std::vector<i64> three_r1_vals;
    std::vector<R1Entry> three_r1_entries;

    // Per-slot 2-op residue bitmask tables (indexed by m_slot 0..45)
    std::array<PerMultTwoOpTable, 64> two_plus;
    std::array<PerMultTwoOpTable, 64> two_minus;

    // 3-op residue hash tables (indexed by m_slot, rem -> three_r1 indices)
    ThreeOpTable three_plus;
    ThreeOpTable three_minus;

    std::vector<Instr> init_ops;

    // Reusable search buffers
    GenValSet expanded_set;
    std::vector<BeamNode> node_pool;
    std::vector<std::vector<LayerItem>> layers;

    GrowingPoolContext(const Puzzle& p, int bw, int mc)
        : puzzle(p), vl(p.value_limit), beam_w(bw), max_cost(mc) {
        expanded_set.init(32768);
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
        r1_map.init(K * K * 2 + 64);
        std::memset(r1_bloom, 0, sizeof(r1_bloom));
        r1_max = 0;
        for (size_t i = 0; i < K; ++i) {
            for (size_t j = i; j < K; ++j) {
                add_r1_pair(pvals[i], pregs[i], pvals[j], pregs[j]);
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

    // Incremental addition of a brand-new pool slot (pool growing, no eviction!).
    void add_pool_slot_incremental(i64 val, uint8_t reg, bool is_target) {
        const uint8_t new_slot = static_cast<uint8_t>(pvals.size());
        pvals.push_back(val);
        pregs.push_back(reg);
        FastDiv fd;
        fd.init(val);
        pfast.push_back(fd);
        p_is_target.push_back(is_target ? 1 : 0);
        p_last_used.push_back(++clock_tick);
        p_use_count.push_back(0);
        reg_to_slot[reg] = new_slot;

        pool_map.insert_if_absent(val, reg);
        refresh_sorted_lists();

        const size_t K = pvals.size();

        // 1. Incremental R1 update: combine new_slot with all 0..K-1.
        for (size_t j = 0; j < K; ++j) {
            add_r1_pair(val, reg, pvals[j], pregs[j]);
        }

        // 2. Incremental TwoOpTable update:
        //    (a) Build two_plus[new_slot] and two_minus[new_slot]
        two_plus[new_slot].clear();
        two_minus[new_slot].clear();
        if (val >= 2) {
            for (size_t ri = 0; ri < K; ++ri) {
                i64 q_u, rem;
                pfast[new_slot].divmod(pvals[ri], q_u, rem);
                two_plus[new_slot].add(rem, static_cast<uint8_t>(ri));
                i64 nrem = (rem == 0) ? 0 : (val - rem);
                two_minus[new_slot].add(nrem, static_cast<uint8_t>(ri));
            }
        }
        //    (b) Add new_slot as r into all existing mi < new_slot
        for (size_t mi = 0; mi + 1 < K; ++mi) {
            const i64 m = pvals[mi];
            if (m < 2) continue;
            i64 q_u, rem;
            pfast[mi].divmod(val, q_u, rem);
            two_plus[mi].add(rem, new_slot);
            i64 nrem = (rem == 0) ? 0 : (m - rem);
            two_minus[mi].add(nrem, new_slot);
        }

        // 3. Incremental ThreeOpTable update (only when val <= MEDIUM_ANCHOR_MAX).
        if (val <= MEDIUM_ANCHOR_MAX) {
            const size_t old_tr1_sz = three_r1_vals.size();
            for (size_t j = 0; j < K; ++j) {
                if (pvals[j] <= MEDIUM_ANCHOR_MAX) {
                    add_three_r1_pair(val, reg, pvals[j], pregs[j]);
                }
            }
            const size_t new_tr1_sz = three_r1_vals.size();
            if (new_tr1_sz > old_tr1_sz) {
                for (uint8_t m_slot : three_m_slots) {
                    if (m_slot == new_slot) continue;
                    index_three_range_for_m(m_slot, old_tr1_sz, new_tr1_sz);
                }
            }
            if (val >= 16) {
                index_three_range_for_m(new_slot, 0, new_tr1_sz);
            }
        }
    }

    // Replace an existing replaceable slot (evict old_val, install new_val in same register).
    void replace_pool_slot(uint8_t slot, i64 new_val, bool is_target) {
        const i64 old_val = pvals[slot];
        const uint8_t reg = pregs[slot];
        const bool old_med = (old_val <= MEDIUM_ANCHOR_MAX);
        const bool new_med = (new_val <= MEDIUM_ANCHOR_MAX);

        const size_t K = pvals.size();

        // Update TwoOpTable for other multipliers mi != slot: remove old_val bit, add new_val bit.
        for (size_t mi = 0; mi < K; ++mi) {
            if (mi == slot) continue;
            const i64 m = pvals[mi];
            if (m < 2) continue;
            i64 q_u, old_rem, new_rem;
            pfast[mi].divmod(old_val, q_u, old_rem);
            two_plus[mi].remove_bit(old_rem, slot);
            two_minus[mi].remove_bit((old_rem == 0) ? 0 : (m - old_rem), slot);

            pfast[mi].divmod(new_val, q_u, new_rem);
            two_plus[mi].add(new_rem, slot);
            two_minus[mi].add((new_rem == 0) ? 0 : (m - new_rem), slot);
        }

        // Update slot metadata.
        pvals[slot] = new_val;
        pfast[slot].init(new_val);
        p_is_target[slot] = is_target ? 1 : 0;
        p_last_used[slot] = ++clock_tick;
        p_use_count[slot] = 0;

        // Rebuild slot's own TwoOpTable.
        two_plus[slot].clear();
        two_minus[slot].clear();
        if (new_val >= 2) {
            for (size_t ri = 0; ri < K; ++ri) {
                i64 q_u, rem;
                pfast[slot].divmod(pvals[ri], q_u, rem);
                two_plus[slot].add(rem, static_cast<uint8_t>(ri));
                two_minus[slot].add((rem == 0) ? 0 : (new_val - rem), static_cast<uint8_t>(ri));
            }
        }

        rebuild_pool_map();
        refresh_sorted_lists();
        rebuild_r1_full();

        // ThreeOpTable: only needs update if old_val or new_val is medium!
        if (old_med) {
            // A medium anchor was evicted -> full clean rebuild of medium ThreeOpTable (~0.25ms).
            rebuild_three_full();
        } else if (new_med) {
            // Replaced a large value with a fresh medium anchor -> incremental ThreeOpTable update!
            const size_t old_tr1_sz = three_r1_vals.size();
            for (size_t j = 0; j < K; ++j) {
                if (pvals[j] <= MEDIUM_ANCHOR_MAX) {
                    add_three_r1_pair(new_val, reg, pvals[j], pregs[j]);
                }
            }
            const size_t new_tr1_sz = three_r1_vals.size();
            if (new_tr1_sz > old_tr1_sz) {
                for (uint8_t m_slot : three_m_slots) {
                    if (m_slot == slot) continue;
                    index_three_range_for_m(m_slot, old_tr1_sz, new_tr1_sz);
                }
            }
            if (new_val >= 16) {
                index_three_range_for_m(slot, 0, new_tr1_sz);
            }
        }
    }

    // Build initial small seed dictionary up to K_seed (leaving remaining slots in free_pool_regs).
    bool build_seed_dictionary(int target_K_seed, i64 seed_max_d,
                               const std::vector<i64>& uncovered_sorted) {
        const int R = puzzle.registers;
        const int n_sv = static_cast<int>(puzzle.starting_values.size());
        if (R < 4) return false;
        pool_cap = R - 2;

        pvals.clear();
        pregs.clear();
        pfast.clear();
        p_is_target.clear();
        p_last_used.clear();
        p_use_count.clear();
        free_pool_regs.clear();
        init_ops.clear();
        std::memset(reg_to_slot, -1, sizeof(reg_to_slot));
        pool_map.init(64);
        clock_tick = 1;

        bool reg_taken[64];
        std::memset(reg_taken, 0, sizeof(reg_taken));

        // 1. Keep unique starting_values in their initial register indices.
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
                p_last_used.push_back(++clock_tick);
                p_use_count.push_back(0);
                reg_to_slot[idx] = sl;
                reg_taken[idx] = true;
            }
        }

        // 2. Collect free registers: prefer indices >= n_sv first, then duplicate sv slots.
        std::vector<uint8_t> avail;
        for (int r = n_sv; r < R; ++r) {
            if (!reg_taken[r]) avail.push_back(static_cast<uint8_t>(r));
        }
        for (int r = 0; r < n_sv; ++r) {
            if (!reg_taken[r]) avail.push_back(static_cast<uint8_t>(r));
        }

        const bool has_one = (pool_map.find(1) != nullptr);
        const size_t need_free = has_one ? 2 : 3;
        if (avail.size() < need_free) return false;

        // Reserve s1 and s0 from the end of avail.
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
                p_last_used.push_back(++clock_tick);
                p_use_count.push_back(0);
                reg_to_slot[dest_reg] = sl;
            }
        }

        // Seed registers (0..protected_count-1) are protected from eviction.
        protected_count = static_cast<int>(pvals.size());

        // All remaining registers go into free_pool_regs for zero-waste harvesting!
        while (avail_ptr < avail.size()) {
            free_pool_regs.push_back(avail[avail_ptr++]);
        }

        max_plus_v = std::max<i64>(uncovered_sorted.empty() ? vl : uncovered_sorted.back(), 10000000LL);
        refresh_sorted_lists();
        rebuild_r1_full();
        rebuild_two_full();
        rebuild_three_full();
        return true;
    }

    // On-the-fly R2(x) check: returns whether x is reachable in 2 ops from V (v op c, v+v, v*v).
    R2Hit check_r2(i64 x) const {
        R2Hit hit;
        if (r1_max == 0 || x < 1 || x > vl) return hit;
        const i128 vl128 = static_cast<i128>(vl);
        const i128 x128 = static_cast<i128>(x);
        const i128 r1m128 = static_cast<i128>(r1_max);
        const i128 max_mul_reach = r1m128 * static_cast<i128>(d_max);
        const i128 max_sq_reach = r1m128 * r1m128;

        if (x128 > max_mul_reach && x128 > max_sq_reach && x128 > r1m128 + static_cast<i128>(d_max)) {
            return hit;
        }

        // Self-ops on v in R1: x = v + v or x = v * v
        if ((x & 1LL) == 0 && x >= 2 && (x >> 1) <= r1_max) {
            if (const uint16_t* p = r1_find_fast(x >> 1)) {
                hit = {true, *p, OP_ADD, REG_S1_SENTINEL, REG_S1_SENTINEL};
                return hit;
            }
        }
        if (x >= 4 && x128 <= max_sq_reach) {
            i64 r = exact_isqrt(x);
            if (r <= r1_max && static_cast<i128>(r) * r == x128) {
                if (const uint16_t* p = r1_find_fast(r)) {
                    hit = {true, *p, OP_MUL, REG_S1_SENTINEL, REG_S1_SENTINEL};
                    return hit;
                }
            }
        }

        const bool can_add_sub_div = (x128 <= r1m128 + static_cast<i128>(d_max)) || (x < d_max);
        bool can_mul_up = true;

        for (uint8_t sl : sorted_all_slots) {
            const i64 c = pvals[sl];
            const uint8_t rc = pregs[sl];

            if (can_add_sub_div) {
                // 1. x = v + c => v = x - c
                if (x > c && (x - c) <= r1_max) {
                    if (const uint16_t* p = r1_find_fast(x - c)) {
                        hit = {true, *p, OP_ADD, REG_S1_SENTINEL, rc};
                        return hit;
                    }
                }
                // 2. x = v - c => v = x + c <= min(vl, r1_max)
                if (x128 + static_cast<i128>(c) <= r1m128 && x128 + static_cast<i128>(c) <= vl128) {
                    if (const uint16_t* p = r1_find_fast(x + c)) {
                        hit = {true, *p, OP_SUB, REG_S1_SENTINEL, rc};
                        return hit;
                    }
                }
                // 3. x = c - v => v = c - x
                if (c > x && (c - x) <= r1_max) {
                    if (const uint16_t* p = r1_find_fast(c - x)) {
                        hit = {true, *p, OP_SUB, rc, REG_S1_SENTINEL};
                        return hit;
                    }
                }
                // 5. x = v / c => v = x * c <= min(vl, r1_max) (c >= 2)
                if (can_mul_up && c >= 2) {
                    i128 xc = x128 * static_cast<i128>(c);
                    if (xc <= r1m128 && xc <= vl128) {
                        if (const uint16_t* p = r1_find_fast(static_cast<i64>(xc))) {
                            hit = {true, *p, OP_DIV, REG_S1_SENTINEL, rc};
                            return hit;
                        }
                    } else {
                        can_mul_up = false;  // sorted ascending by c!
                    }
                }
                // 6. x = c / v => v = c / x (exact, c > x)
                if (c > x && (c % x) == 0) {
                    i64 v = c / x;
                    if (v <= r1_max) {
                        if (const uint16_t* p = r1_find_fast(v)) {
                            hit = {true, *p, OP_DIV, rc, REG_S1_SENTINEL};
                            return hit;
                        }
                    }
                }
            }
            // 4. x = v * c => v = x / c (exact, c >= 2)
            if (c >= 2 && x >= c && x128 <= r1m128 * static_cast<i128>(c)) {
                i64 q, rem;
                pfast[sl].divmod(x, q, rem);
                if (rem == 0 && q <= r1_max) {
                    if (const uint16_t* p = r1_find_fast(q)) {
                        hit = {true, *p, OP_MUL, REG_S1_SENTINEL, rc};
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
        if (check_r2(x).found) return 2;
        return INF_COST;
    }

    inline int fast_cost_le1(i64 x) const {
        if (x < 1 || x > vl) return INF_COST;
        if (x <= d_max && pool_map.find(x) != nullptr) return 0;
        if (x <= r1_max && r1_find_fast(x) != nullptr) return 1;
        return INF_COST;
    }

    inline void emit_r1(uint16_t r1_idx, uint8_t dest, std::vector<Instr>& out) const {
        const R1Entry& e = r1_entries[r1_idx];
        out.push_back({e.op, e.ra, e.rb, dest});
    }

    inline void emit_three_r1(uint16_t tr1_idx, uint8_t dest, std::vector<Instr>& out) const {
        const R1Entry& e = three_r1_entries[tr1_idx];
        out.push_back({e.op, e.ra, e.rb, dest});
    }

    inline void emit_r2(const R2Hit& hit, uint8_t dest, std::vector<Instr>& out) const {
        emit_r1(hit.r1_idx, s1, out);
        uint8_t a = (hit.src_a == REG_S1_SENTINEL) ? s1 : hit.src_a;
        uint8_t b = (hit.src_b == REG_S1_SENTINEL) ? s1 : hit.src_b;
        out.push_back({hit.op2, a, b, dest});
    }

    // Backward beam search to synthesize `val` into `s0` within `budget` ops (inclusive).
    SearchResult search(i64 val, int budget, int cur_beam_w = -1) {
        SearchResult res;
        if (budget < 0 || val < 1 || val > vl) return res;
        const int eff_beam_w = (cur_beam_w > 0) ? cur_beam_w : beam_w;

        // Exact terminal checks at root (cost 0, 1, 2).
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

        R2Hit root_r2 = check_r2(val);
        if (root_r2.found) {
            res.found = true;
            res.cost = 2;
            emit_r2(root_r2, s0, res.ops);
            return res;
        }
        if (budget == 2) return res;

        const int eff_max_cost = std::min(budget, max_cost);
        int best_total = eff_max_cost + 1;
        int32_t best_node = -1;
        TermKind best_term = TERM_NONE;
        uint8_t best_term_preg = 0;
        uint16_t best_term_r1 = 0;
        R2Hit best_term_r2;

        expanded_set.clear();
        node_pool.clear();
        std::vector<i64> layer_cap(static_cast<size_t>(eff_max_cost) + 1, std::numeric_limits<i64>::max());
        for (int g = 0; g <= eff_max_cost; ++g) layers[g].clear();

        node_pool.push_back({val, -1, 0, 0, STEP_NONE});
        layers[0].push_back({val, 0});

        const i128 vl128 = static_cast<i128>(vl);
        const size_t compact_thresh = static_cast<size_t>(eff_beam_w) * 3;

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

        auto push_child = [&](int next_g, i64 q, int32_t parent_idx, uint16_t aux_idx,
                              uint8_t m_reg, StepKind kind) {
            if (next_g >= best_total || q < 1 || q > vl) return;

            // O(1) V / R1 terminal checks immediately so beam pruning never drops them.
            if (q <= d_max) {
                if (const uint8_t* pr = pool_map.find(q)) {
                    int32_t nid = static_cast<int32_t>(node_pool.size());
                    node_pool.push_back({q, parent_idx, aux_idx, m_reg, static_cast<uint8_t>(kind)});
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
                    node_pool.push_back({q, parent_idx, aux_idx, m_reg, static_cast<uint8_t>(kind)});
                    best_total = next_g + 1;
                    best_node = nid;
                    best_term = TERM_R1;
                    best_term_r1 = *r1p;
                    return;
                }
            }
            if (next_g + 1 >= best_total) return;
            if (q >= layer_cap[next_g]) return;
            if (expanded_set.contains(q)) return;

            int32_t nid = static_cast<int32_t>(node_pool.size());
            node_pool.push_back({q, parent_idx, aux_idx, m_reg, static_cast<uint8_t>(kind)});
            layers[next_g].push_back({q, nid});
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

            // Check R2 terminals on the pruned beam for g > 0 if g + 2 < best_total.
            if (g > 0 && g + 2 < best_total) {
                for (const LayerItem& item : cur) {
                    if (g + 2 >= best_total) break;
                    R2Hit h = check_r2(item.val);
                    if (h.found) {
                        best_total = g + 2;
                        best_node = item.nid;
                        best_term = TERM_R2;
                        best_term_r2 = h;
                        break;
                    }
                }
            }

            if (g + 1 >= best_total) break;

            const int g1 = g + 1;
            const int g2 = g + 2;
            const int g3 = g + 3;

            for (const LayerItem& item : cur) {
                if (g1 >= best_total) break;
                const i64 x = item.val;
                const int32_t nid = item.nid;

                const bool do_g2 = (g2 < best_total);
                const bool do_g3 = (g3 < best_total);
                // Keep cap2/cap3 tight even when large targets sit in V (which push r1_max to vl).
                const i64 med_r1_cap = std::min(r1_max, std::max<i64>(three_r1_max, 1000000000LL));
                const i64 cap2 = (g2 <= eff_max_cost)
                                     ? std::max(layer_cap[g2], ((g <= 1) ? r1_max : med_r1_cap) + 1)
                                     : 0;
                const i64 cap3 = (g3 <= eff_max_cost) ? std::max(layer_cap[g3], three_r1_max + 1) : 0;

                // Largest pool value strictly less than x (for tight 2-op plus pruning).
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

                // Iterate m from LARGEST to SMALLEST so layer_cap tightens immediately.
                for (int idx_m = static_cast<int>(sorted_m_ge2_slots.size()) - 1; idx_m >= 0; --idx_m) {
                    const uint8_t mi = sorted_m_ge2_slots[static_cast<size_t>(idx_m)];
                    const i64 m = pvals[mi];
                    const uint8_t mreg = pregs[mi];
                    i64 q_exact, rem;
                    pfast[mi].divmod(x, q_exact, rem);

                    // 1-op exact x / m
                    if (rem == 0 && q_exact >= 1 && g1 < best_total) {
                        push_child(g1, q_exact, nid, 0, mreg, STEP_DIV_M);
                    }

                    // 2-op steps: x = q * m +- r (m, r in V)
                    if (do_g2 && g2 < best_total) {
                        const bool can_2p = (x > m) && (x <= max_r_lt_x || (q_exact - (max_r_lt_x / m) - 1) < cap2);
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

                    // 3-op steps: x = q * m +- v (16 <= m <= MEDIUM_ANCHOR_MAX, v in three_r1)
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

                // Remaining 1-op steps: half, isqrt, division trick (x * d <= vl), and x +- r.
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
                    // 1-op division trick: x * d <= vl for small d in V (fwd: src / d)
                    if (!sorted_small_d_slots.empty() && (g == 0 || x <= 10000000LL)) {
                        const size_t max_small = std::min<size_t>(sorted_small_d_slots.size(), 8);
                        for (size_t di = 0; di < max_small; ++di) {
                            uint8_t dsl = sorted_small_d_slots[di];
                            i64 d = pvals[dsl];
                            i128 xd = static_cast<i128>(x) * static_cast<i128>(d);
                            if (xd > vl128) break;  // sorted ascending!
                            push_child(g1, static_cast<i64>(xd), nid, 0, pregs[dsl], STEP_MUL_D);
                        }
                    }
                    // 1-op x +- r (at root g == 0, or for x <= 10^7)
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

        // Reconstruct forward instructions from terminal node back to root.
        std::vector<int32_t> path;
        for (int32_t cur = best_node; cur != -1; cur = node_pool[cur].parent) {
            path.push_back(cur);
        }

        res.ops.clear();
        res.ops.reserve(static_cast<size_t>(best_total));
        uint8_t src_reg = s0;

        if (best_term == TERM_POOL) {
            src_reg = best_term_preg;
        } else if (best_term == TERM_R1) {
            emit_r1(best_term_r1, s0, res.ops);
            src_reg = s0;
        } else if (best_term == TERM_R2) {
            emit_r2(best_term_r2, s0, res.ops);
            src_reg = s0;
        }

        for (size_t p = 0; p + 1 < path.size(); ++p) {
            const BeamNode& node = node_pool[path[p]];
            switch (static_cast<StepKind>(node.kind)) {
                case STEP_DIV_M:
                    res.ops.push_back({OP_MUL, src_reg, node.m_reg, s0});
                    break;
                case STEP_MUL_D:
                    res.ops.push_back({OP_DIV, src_reg, node.m_reg, s0});
                    break;
                case STEP_SQRT:
                    res.ops.push_back({OP_MUL, src_reg, src_reg, s0});
                    break;
                case STEP_HALF:
                    res.ops.push_back({OP_ADD, src_reg, src_reg, s0});
                    break;
                case STEP_SUB_R:
                    res.ops.push_back({OP_ADD, src_reg, static_cast<uint8_t>(node.aux_idx), s0});
                    break;
                case STEP_ADD_R:
                    res.ops.push_back({OP_SUB, src_reg, static_cast<uint8_t>(node.aux_idx), s0});
                    break;
                case STEP_RSUB:
                    res.ops.push_back({OP_SUB, static_cast<uint8_t>(node.aux_idx), src_reg, s0});
                    break;
                case STEP_2OP_PLUS:
                    res.ops.push_back({OP_MUL, src_reg, node.m_reg, s0});
                    res.ops.push_back({OP_ADD, s0, static_cast<uint8_t>(node.aux_idx), s0});
                    break;
                case STEP_2OP_MINUS:
                    res.ops.push_back({OP_MUL, src_reg, node.m_reg, s0});
                    res.ops.push_back({OP_SUB, s0, static_cast<uint8_t>(node.aux_idx), s0});
                    break;
                case STEP_3OP_PLUS:
                    emit_three_r1(node.aux_idx, s1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, node.m_reg, s0});
                    res.ops.push_back({OP_ADD, s0, s1, s0});
                    break;
                case STEP_3OP_MINUS:
                    emit_three_r1(node.aux_idx, s1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, node.m_reg, s0});
                    res.ops.push_back({OP_SUB, s0, s1, s0});
                    break;
                default:
                    return SearchResult{};
            }
            src_reg = s0;
        }

        res.found = true;
        res.cost = static_cast<int>(res.ops.size());
        return res;
    }

    // Build `val >= 2` into `s0` using pure binary double-and-add (guaranteed valid fallback).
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

    // Simulate candidate ops on a snapshot of `sim_regs` to verify legality and final result == expected.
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

    // Safe 2-scratch-register emitter for `base = P * q` (or `P / d`) combined with `+- delta`.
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

        // Way 1: build base into s0 first, then apply delta if delta doesn't need s0 (cost 0 or 1).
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
            // sr_del.ops is 1 R1 op reading only pool regs; redirect its dest to s1!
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

        // Way 2: build delta into s0 first (freely using s0, s1), then build base into s1!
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

        // Way 3: build base into s1, then run sr_del into s0 if sr_del doesn't touch s1!
        if (sr_fac.found && !ops_use_reg(sr_del.ops, s1)) {
            out = sr_fac.ops;
            out.push_back({scale_op, p_reg, s0, s1});
            out.insert(out.end(), sr_del.ops.begin(), sr_del.ops.end());
            out.push_back({off_op, s1, s0, s0});
            return true;
        }
        return false;
    }

    // Safe 2-scratch-register emitter for rational `(p * P) / d +- delta` (trying both Order B and Order A).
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

        // Helper for building a step `s1 = s1 op val` without touching s1 during val's computation.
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

        // Order B (divide-first): s1 = P / d; s1 = s1 * p; s0 = s1 +- delta (always respects vl).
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
            // Variant B2: if delta == 0 and d has cost <= 1, build p -> s0 first, then s1 = P / d, then s1 * s0 -> s0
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
            // Variant B3: if delta has cost >= 2 and uses s1, while d and p both have cost <= 1:
            // build delta -> s0 first, then s1 = P / d; s1 = s1 * p (if p==2 or p in V) -> s0 = s1 +- s0!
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

        // Order A (multiply-first): s1 = P * p (<= vl); s1 = s1 / d; s0 = s1 +- delta.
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
            // Variant A2: delta == 0 and p has cost <= 1 (or p == 2): build d -> s0, then s1 = P * p, then s1 / s0 -> s0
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

    // Quick estimated cost for greedy-cheapest-next ordering (microseconds, zero beam search).
    int quick_estimate_cost(i64 T) const {
        if (T <= d_max && pool_map.find(T) != nullptr) return 0;
        if (T <= r1_max && r1_map.find(T) != nullptr) return 10;
        if (check_r2(T).found) return 20;

        const i128 vl128 = static_cast<i128>(vl);
        const double log_base = std::max(3.0, std::log2(static_cast<double>(std::max<i64>(2, med_d_max))));
        auto bits_to_score = [&](i64 val) -> int {
            if (val <= 1) return 0;
            int c1 = fast_cost_le1(val);
            if (c1 <= 1) return c1 * 10;
            double steps = std::ceil(std::log2(static_cast<double>(val)) / log_base);
            int est_ops = std::max(2, static_cast<int>(steps * 2.0) + 1);
            return est_ops * 10 + std::min(9, bitlen64(val) / 7);
        };

        int best = bits_to_score(T);

        // 1-op exact divisor from pool: T = q * m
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

        // Fast pool-node relation checks against all P in V
        for (size_t sl = 0; sl < pvals.size(); ++sl) {
            const i64 P = pvals[sl];
            if (P == T) return 0;
            if (static_cast<i128>(P) + P == static_cast<i128>(T) ||
                static_cast<i128>(P) * P == static_cast<i128>(T)) {
                return 10;
            }

            // P +- delta
            i64 delta = (T > P) ? (T - P) : (P - T);
            if (delta < T) {
                int sc = 10 + bits_to_score(delta);
                if (sc < best) best = sc;
            }

            // q * P +- delta (q >= 2)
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

            // P / d +- delta (P > T)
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

            // Small rational (p * P) / d +- delta for d <= 16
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

    // Unified search for target T into s0: Backward Beam Search + Direct Pool-Node Relation Linking.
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
        SearchResult direct = search(T, max_cost, beam_w);
        if (direct.found) {
            if (direct.cost == 0) return {};  // already in V
            accept_if_better(std::move(direct.ops));
            if (best_cost <= 1) return best_ops;
        }

        // 2. Direct Pool-Node Relation Linking against EVERY live value P in V.
        const i128 vl128 = static_cast<i128>(vl);
        const size_t K = pvals.size();

        enum RelKind : uint8_t {
            REL_DELTA = 0,  // P +- delta
            REL_MUL,        // q * P +- delta
            REL_DIV,        // (P / d) +- delta
            REL_RAT         // (p * P) / d +- delta
        };

        struct RelCand {
            RelKind kind;
            uint8_t p_reg;
            i64 P;
            i64 p1;     // q or p
            i64 p2;     // d
            i64 delta;
            bool sub_d;
            int est_score;
        };
        std::vector<RelCand> cands;
        cands.reserve(256);

        auto fast_est = [&](i64 v) -> int {
            if (v <= 1) return 0;
            int c1 = fast_cost_le1(v);
            if (c1 <= 1) return c1 * 6;
            return 12 + bitlen64(v);
        };

        int small_d_c2[65];
        for (int d = 2; d <= 64; ++d) small_d_c2[d] = fast_cost_le2(d);

        bool hit_1op = false;
        for (size_t sl = 0; sl < K && !hit_1op; ++sl) {
            const i64 P = pvals[sl];
            const uint8_t preg = pregs[sl];
            if (P == T) return {};

            // 1-op self checks: 2*P, P*P
            if (static_cast<i128>(P) + P == static_cast<i128>(T)) {
                accept_if_better({{OP_ADD, preg, preg, s0}});
                hit_1op = true;
                break;
            }
            if (static_cast<i128>(P) * P == static_cast<i128>(T)) {
                accept_if_better({{OP_MUL, preg, preg, s0}});
                hit_1op = true;
                break;
            }

            // (a) P +- delta
            {
                bool sub_d = (P > T);
                i64 delta = sub_d ? (P - T) : (T - P);
                if (delta > 0) {
                    int c2 = fast_cost_le2(delta);
                    if (c2 <= 2 && c2 + 1 < best_cost) {
                        SearchResult sd = search(delta, c2);
                        if (sd.found) {
                            std::vector<Instr> seq;
                            if (sd.cost == 0) {
                                seq.push_back({sub_d ? OP_SUB : OP_ADD, preg, sd.pool_reg, s0});
                            } else {
                                seq = std::move(sd.ops);
                                seq.push_back({sub_d ? OP_SUB : OP_ADD, preg, s0, s0});
                            }
                            accept_if_better(std::move(seq));
                            if (best_cost <= 1) {
                                hit_1op = true;
                                break;
                            }
                        }
                    } else if (delta < (T >> 1) || delta <= 1000000LL) {
                        cands.push_back({REL_DELTA, preg, P, 0, 0, delta, sub_d, 6 + fast_est(delta)});
                    }
                }
            }

            // (b) q * P +- delta (q >= 2, q * P <= vl)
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
                            SearchResult sq = (q == 2) ? SearchResult{} : search(q, qc);
                            SearchResult sd = (delta == 0) ? SearchResult{} : search(delta, dc);
                            std::vector<Instr> seq;
                            if (try_emit_scale_delta(preg, false, q, sq, delta, sub_d, sd, seq)) {
                                accept_if_better(std::move(seq));
                                if (best_cost <= 1) {
                                    hit_1op = true;
                                    break;
                                }
                            }
                        }
                    } else if (delta == 0) {
                        cands.push_back({REL_MUL, preg, P, q, 0, 0, false,
                                         6 + (q == 2 ? 0 : fast_est(q))});
                    } else if ((delta <= (T >> 2) || delta <= 1000000LL) &&
                               (q <= 10000000LL || qc <= 2)) {
                        cands.push_back({REL_MUL, preg, P, q, 0, delta, sub_d,
                                         12 + (q == 2 ? 0 : fast_est(q)) + fast_est(delta)});
                    }
                }
            }
            if (hit_1op) break;

            // (c) P / d +- delta (P > T, d >= 2, P % d == 0)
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
                            SearchResult sf = search(d, dc_div);
                            SearchResult sd = (delta == 0) ? SearchResult{} : search(delta, dc_off);
                            std::vector<Instr> seq;
                            if (try_emit_scale_delta(preg, true, d, sf, delta, sub_d, sd, seq)) {
                                accept_if_better(std::move(seq));
                                if (best_cost <= 1) {
                                    hit_1op = true;
                                    break;
                                }
                            }
                        }
                    } else if (delta == 0 || ((delta <= (T >> 2) || delta <= 1000000LL) &&
                                              (d <= 10000000LL || dc_div <= 2))) {
                        cands.push_back({REL_DIV, preg, P, 0, d, delta, sub_d,
                                         6 + (delta > 0 ? 6 : 0) + fast_est(d) + fast_est(delta)});
                    }
                }
            }
            if (hit_1op) break;

            // (d) Rational (p * P) / d +- delta (both Order A and Order B respecting value_limit)
            if (best_cost > 2 && P >= 16 &&
                (p_is_target[sl] || P > 10000LL || static_cast<i128>(P) * 64 >= static_cast<i128>(T))) {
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
                                SearchResult sp = (p == 2) ? SearchResult{} : search(p, pc);
                                SearchResult sd_div = search(d, dc_div);
                                SearchResult s_off = (delta == 0) ? SearchResult{} : search(delta, oc);
                                std::vector<Instr> seq;
                                if (try_emit_rational(preg, P, p, sp, d, sd_div, delta, sub_d, s_off, seq)) {
                                    accept_if_better(std::move(seq));
                                }
                            }
                        } else if (delta == 0) {
                            if (p <= 1000000LL || pc <= 2) {
                                cands.push_back({REL_RAT, preg, P, p, d, 0, false,
                                                 12 + d_est + (p == 2 ? 0 : fast_est(p))});
                            }
                        } else if ((delta <= (T >> 5) || delta <= 100000LL) &&
                                   (p <= 100000LL || pc <= 2)) {
                            cands.push_back({REL_RAT, preg, P, p, d, delta, sub_d,
                                             18 + d_est + (p == 2 ? 0 : fast_est(p)) + fast_est(delta)});
                        }
                    }
                }
            }
        }

        // Pass 2: Beam search on top promising pool-node relation candidates.
        if (!hit_1op && best_cost > 2 && !cands.empty()) {
            std::sort(cands.begin(), cands.end(),
                      [](const RelCand& a, const RelCand& b) { return a.est_score < b.est_score; });

            const int sub_bw = std::min(beam_w, 140);
            int evals = 0;
            int rat_evals = 0;
            const int max_evals = 6;
            for (const auto& c : cands) {
                if (evals >= max_evals || best_cost <= 2) break;
                if (c.kind == REL_RAT && rat_evals >= 2) continue;
                ++evals;
                if (c.kind == REL_RAT) ++rat_evals;

                if (c.kind == REL_DELTA) {
                    int bud = std::min(max_cost, best_cost - 2);
                    if (bud < 1) continue;
                    SearchResult sd = search(c.delta, bud, sub_bw);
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
                } else if (c.kind == REL_MUL) {
                    SearchResult sq;
                    int base_ops = 1;
                    if (c.p1 != 2) {
                        int qb = std::min(max_cost, best_cost - (c.delta > 0 ? 3 : 2));
                        if (qb < 0) continue;
                        sq = search(c.p1, qb, sub_bw);
                        if (!sq.found) continue;
                        base_ops = sq.cost + 1;
                    }
                    SearchResult sd;
                    if (c.delta > 0) {
                        int db = std::min(max_cost, best_cost - base_ops - 2);
                        if (db < 0) continue;
                        sd = search(c.delta, db, sub_bw);
                        if (!sd.found) continue;
                    }
                    std::vector<Instr> seq;
                    if (try_emit_scale_delta(c.p_reg, false, c.p1, sq, c.delta, c.sub_d, sd, seq)) {
                        accept_if_better(std::move(seq));
                    }
                } else if (c.kind == REL_DIV) {
                    int db_div = std::min(max_cost, best_cost - (c.delta > 0 ? 3 : 2));
                    if (db_div < 0) continue;
                    SearchResult sf = search(c.p2, db_div, sub_bw);
                    if (!sf.found) continue;
                    int base_ops = sf.cost + 1;
                    SearchResult sd;
                    if (c.delta > 0) {
                        int db = std::min(max_cost, best_cost - base_ops - 2);
                        if (db < 0) continue;
                        sd = search(c.delta, db, sub_bw);
                        if (!sd.found) continue;
                    }
                    std::vector<Instr> seq;
                    if (try_emit_scale_delta(c.p_reg, true, c.p2, sf, c.delta, c.sub_d, sd, seq)) {
                        accept_if_better(std::move(seq));
                    }
                } else if (c.kind == REL_RAT) {
                    int db_div = std::min(max_cost, best_cost - (c.delta > 0 ? 4 : 3));
                    if (db_div < 0) continue;
                    SearchResult sd_div = search(c.p2, db_div, sub_bw);
                    if (!sd_div.found) continue;
                    SearchResult sp;
                    int p_ops = 1;
                    if (c.p1 != 2) {
                        int pb = std::min(max_cost, best_cost - (sd_div.cost + 1) - (c.delta > 0 ? 3 : 2));
                        if (pb < 0) continue;
                        sp = search(c.p1, pb, sub_bw);
                        if (!sp.found) continue;
                        p_ops = sp.cost + 1;
                    }
                    SearchResult s_off;
                    if (c.delta > 0) {
                        int ob = std::min(max_cost, best_cost - (sd_div.cost + 1) - p_ops - 2);
                        if (ob < 0) continue;
                        s_off = search(c.delta, ob, sub_bw);
                        if (!s_off.found) continue;
                    }
                    std::vector<Instr> seq;
                    if (try_emit_rational(c.p_reg, c.P, c.p1, sp, c.p2, sd_div, c.delta, c.sub_d, s_off, seq)) {
                        accept_if_better(std::move(seq));
                    }
                }
            }
        }

        // 3. Near-square shortcut: T = sr^2 +- delta (quick check for sr, sr+1)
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
                SearchResult sd;
                if (delta > 0) {
                    int dc = fast_cost_le2(delta);
                    if (dc > 1) continue;  // only quick V/R1 offsets so s0/s1 emission is clean & fast
                    sd = search(delta, dc);
                    if (!sd.found) continue;
                    d_ops = sd.cost + 1;
                }
                int rb = std::min(max_cost, best_cost - 2 - d_ops);
                if (rb < 0) continue;
                SearchResult srr = search(r, rb, std::min(beam_w, 160));
                if (!srr.found || srr.cost + 1 + d_ops >= best_cost) continue;

                std::vector<Instr> seq;
                if (srr.cost == 0) {
                    seq.push_back({OP_MUL, srr.pool_reg, srr.pool_reg, s0});
                } else {
                    seq = std::move(srr.ops);
                    seq.push_back({OP_MUL, s0, s0, s0});
                }
                if (delta > 0) {
                    if (sd.cost == 0) {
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

        // Per-target guaranteed binary fallback if search couldn't find within max_cost.
        if (best_ops.empty()) {
            build_binary_into_s0(T, best_ops);
        }
        return best_ops;
    }

    // Choose a replaceable pool slot to evict when pool is full, respecting:
    //  - never evict protected seed slots (0..protected_count-1)
    //  - never evict a register still read after step_k in the current target's op chain
    //  - never evict a slot already claimed by another step in the same target
    //  - keep medium-scale anchors (<= 2e6) and recent targets balanced.
    int choose_victim_slot(bool inserting_is_target, i64 inserting_val, int step_k,
                           const int last_read_in_ops[64], const bool slot_claimed[64]) const {
        const int K = static_cast<int>(pvals.size());
        if (protected_count >= K) return -1;

        int n_med_total = 0;
        int n_large_repl = 0;
        for (int sl = 0; sl < K; ++sl) {
            if (pvals[sl] <= MEDIUM_ANCHOR_MAX) ++n_med_total;
            else if (sl >= protected_count) ++n_large_repl;
        }

        const int repl_count = K - protected_count;
        const int min_large_cache = std::min(10, std::max(4, repl_count / 3));
        const int max_med_quota = std::max(protected_count, pool_cap - min_large_cache);

        // If inserting a non-target intermediate when pool is full:
        // Only harvest if it is a medium anchor and we have room under max_med_quota
        // (or an unused large non-target intermediate to evict).
        const bool ins_med = (inserting_val <= MEDIUM_ANCHOR_MAX);
        if (!inserting_is_target) {
            if (!ins_med) return -1;
            if (n_med_total >= max_med_quota) return -1;
        }

        int best_slot = -1;
        int best_tier = 1000;
        uint32_t best_use = std::numeric_limits<uint32_t>::max();
        uint32_t best_time = std::numeric_limits<uint32_t>::max();

        for (int sl = protected_count; sl < K; ++sl) {
            if (slot_claimed[sl]) continue;
            uint8_t r = pregs[sl];
            if (last_read_in_ops[r] > step_k) continue;  // still needed later in this chain!

            const bool sl_med = (pvals[sl] <= MEDIUM_ANCHOR_MAX);
            const bool sl_tgt = (p_is_target[sl] != 0);

            int tier = 10;
            if (!inserting_is_target) {
                // Only evict a large non-target intermediate, or an excess large target.
                if (!sl_med && !sl_tgt) tier = 0;
                else if (!sl_med && n_large_repl > min_large_cache) tier = 1;
                else continue;
            } else if (!ins_med) {
                // Inserting a large target (> 2e6):
                // Prefer evicting old large non-target intermediate, then old large target (rolling cache).
                // Only evict a medium anchor if large cache is below min_large_cache (or med exceeds quota).
                if (!sl_med && !sl_tgt) tier = 0;
                else if (!sl_med && sl_tgt) tier = (n_large_repl >= min_large_cache) ? 1 : 3;
                else if (sl_med && n_med_total > max_med_quota) tier = 2;
                else tier = 4;
            } else {
                // Inserting a medium target (<= 2e6):
                if (!sl_med && !sl_tgt) tier = 0;
                else if (!sl_med && n_large_repl > min_large_cache) tier = 1;
                else if (sl_med && !sl_tgt) tier = 2;
                else if (sl_med && sl_tgt) tier = 3;
                else tier = 4;
            }

            // Within the same tier: for rolling large targets, pure FIFO/LRU (oldest last_used);
            // for medium anchors, lowest use_count first, then oldest last_used.
            uint32_t ukey = sl_med ? p_use_count[sl] : 0;
            uint32_t tkey = p_last_used[sl];
            if (tier < best_tier ||
                (tier == best_tier && (ukey < best_use || (ukey == best_use && tkey < best_time)))) {
                best_tier = tier;
                best_use = ukey;
                best_time = tkey;
                best_slot = sl;
            }
        }
        return best_slot;
    }

    // Solve all uncovered targets with either greedy-cheapest-next or ascending order,
    // harvesting targets AND useful intermediates directly into the growing pool at 0 extra ops.
    std::vector<Instr> solve_targets(const std::vector<i64>& uncovered_sorted, bool greedy_order,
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

        for (const auto& ins : init_ops) sim_step(ins);

        if (prog.size() + num_remaining >= cap_ops) return {};

        size_t asc_cursor = 0;

        while (num_remaining > 0) {
            if (prog.size() + num_remaining >= cap_ops) return {};

            // Pick next uncovered target according to ordering strategy.
            size_t chosen_ti = M;
            if (!greedy_order) {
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

            const i64 T = uncovered_sorted[chosen_ti];
            if (pool_map.find(T) != nullptr) {
                covered[chosen_ti] = 1;
                --num_remaining;
                continue;
            }

            std::vector<Instr> raw_ops = find_best_ops_for_target(T, sim_regs, sim_def);
            if (raw_ops.empty()) {
                // Already in V (shouldn't happen here, but guard safely).
                covered[chosen_ti] = 1;
                --num_remaining;
                continue;
            }

            const size_t L = raw_ops.size();
            if (prog.size() + L + (num_remaining > 0 ? num_remaining - 1 : 0) >= cap_ops) {
                return {};
            }

            // Simulate raw_ops on a temporary copy to record intermediate values and last_read_in_ops.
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

            // Record usage of existing pool registers before harvesting/eviction.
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

            // Decide which steps to harvest into pool registers at ZERO extra ops!
            // Priority order:
            //   1. Final step L-1 (target T) and any intermediate step that hits an uncovered target.
            //   2. Medium-scale distinct intermediates (2 <= v <= 2e6).
            //   3. Large distinct intermediates (v > 2e6, closer to target first) while free slots exist.
            std::vector<uint8_t> dest_reg(L);
            for (size_t k = 0; k < L; ++k) dest_reg[k] = raw_ops[k].d;

            struct HarvestAction {
                size_t step_k;
                i64 val;
                bool is_new_slot;  // true = popped from free_pool_regs, false = replaced victim_slot
                uint8_t reg;
                int victim_slot;
                bool is_target;
            };
            std::vector<HarvestAction> actions;

            std::vector<size_t> cand_steps;
            cand_steps.reserve(L);
            // 1. Target step(s)
            cand_steps.push_back(L - 1);
            for (size_t k = 0; k + 1 < L; ++k) {
                if (is_uncovered_target(step_vals[k])) cand_steps.push_back(k);
            }
            // 2. Medium-scale intermediates
            for (size_t k = 0; k + 1 < L; ++k) {
                i64 v = step_vals[k];
                if (v >= 2 && v <= MEDIUM_ANCHOR_MAX && !is_uncovered_target(v)) {
                    cand_steps.push_back(k);
                }
            }
            // 3. Large intermediates (from latest to earliest)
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
                    // Zero-waste allocation from free pool registers!
                    uint8_t new_r = free_pool_regs.back();
                    free_pool_regs.pop_back();
                    dest_reg[k] = new_r;
                    harvested_vals.push_back(v);
                    actions.push_back({k, v, true, new_r, -1, is_tgt});
                } else {
                    // Pool is full: try replacement policy.
                    int victim = choose_victim_slot(is_tgt, v, static_cast<int>(k),
                                                    last_read_in_ops, slot_claimed);
                    if (victim >= 0) {
                        slot_claimed[victim] = true;
                        uint8_t vr = pregs[victim];
                        dest_reg[k] = vr;
                        harvested_vals.push_back(v);
                        actions.push_back({k, v, false, vr, victim, is_tgt});
                    }
                }
            }

            // Forward register renaming so downstream reads of s0/s1 follow redirected destinations!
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

            // Safety verification on rewritten sequence before committing!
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
                // Rollback any popped free registers and emit raw_ops untouched (into s0).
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
                // Commit all harvested values into the growing pool & incremental tables!
                for (const auto& act : actions) {
                    if (act.is_new_slot) {
                        add_pool_slot_incremental(act.val, act.reg, act.is_target);
                    } else {
                        replace_pool_slot(static_cast<uint8_t>(act.victim_slot), act.val, act.is_target);
                    }
                }
            }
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

    // Always start with a guaranteed-valid baseline candidate.
    std::vector<Instr> best_prog = solve_baseline_fallback(p, uncovered);
    bool has_best = verify_program(p, best_prog);

    // Exact tiny BFS for small value_limit <= 32 puzzles.
    if (p.value_limit <= 32 && uncovered.size() <= 6) {
        auto tiny_cand = solve_tiny_bfs(p, uncovered);
        if (!tiny_cand.empty() && (!has_best || tiny_cand.size() < best_prog.size()) &&
            verify_program(p, tiny_cand)) {
            best_prog = std::move(tiny_cand);
            has_best = true;
        }
    }

    const int R = p.registers;
    const bool has_one = std::binary_search(sv_sorted.begin(), sv_sorted.end(), 1LL);
    const int min_K = static_cast<int>(sv_sorted.size()) + (has_one ? 0 : 1);
    const int max_K = R - 2;
    if (R < 4 || min_K > max_K) {
        return best_prog;
    }

    const i64 max_t = uncovered.back();

    // Sweep K_seed in {6, 12, 18, 26}, ordered so 18 & 12 run first to tighten branch-and-bound.
    struct SeedCfg {
        int k_seed;
        i64 max_d;
    };
    const SeedCfg raw_cfgs[4] = {
        {18, std::min<i64>(p.value_limit, std::min<i64>(max_t, 500000LL))},
        {12, std::min<i64>(p.value_limit, std::min<i64>(max_t, 150000LL))},
        {26, std::min<i64>(p.value_limit, std::min<i64>(max_t, 1500000LL))},
        {6, std::min<i64>(p.value_limit, std::min<i64>(max_t, 10000LL))},
    };

    std::vector<SeedCfg> cfgs;
    for (const auto& rc : raw_cfgs) {
        int ck = std::max(min_K, std::min(max_K, rc.k_seed));
        i64 md = std::max<i64>(2, rc.max_d);
        bool dup = false;
        for (const auto& ex : cfgs) {
            if (ex.k_seed == ck && ex.max_d == md) {
                dup = true;
                break;
            }
        }
        if (!dup) cfgs.push_back({ck, md});
    }

    const int beam_w = 350;
    const int max_cost = 18;
    GrowingPoolContext ctx(p, beam_w, max_cost);

    const bool two_orders = (uncovered.size() > 1);
    const bool order_flags[2] = {true, false};  // Greedy-cheapest-next first, then Ascending

    for (const auto& cfg : cfgs) {
        for (int oi = 0; oi < (two_orders ? 2 : 1); ++oi) {
            if (!ctx.build_seed_dictionary(cfg.k_seed, cfg.max_d, uncovered)) continue;
            size_t cap_ops = has_best ? best_prog.size() : static_cast<size_t>(MAX_INSTRUCTIONS + 1);
            std::vector<Instr> cand = ctx.solve_targets(uncovered, order_flags[oi], cap_ops);
            if (!cand.empty() && (!has_best || cand.size() < best_prog.size()) &&
                verify_program(p, cand)) {
                best_prog = std::move(cand);
                has_best = true;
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
