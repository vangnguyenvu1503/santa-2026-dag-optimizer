// High-speed OpenMP-parallel dictionary + backward beam search solver for Santa 2026.
// Compiled with: g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/dict_beam_solver.cpp -o bin/dict_beam_solver.exe
//
// Protocol (stdin -> stdout):
//   Reads JSONL (one puzzle JSON object per non-empty line):
//     {"id":"...", "starting_values":[...], "targets":[...], "value_limit":N, "registers":48}
//   Writes JSONL in exact input order:
//     {"id":"...", "program":[["+",0,1,2],...]}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using i128 = __int128_t;
using u128 = __uint128_t;
using u64 = uint64_t;
using i64 = int64_t;

// Exact fast 64-bit unsigned division/modulo for x < 2^62 and m >= 2 using __uint128_t.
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

static constexpr int MAX_INSTRUCTIONS = 4096;
static constexpr int MAX_PROGRAM_BYTES = 131072;

static constexpr uint8_t OP_ADD = 0;
static constexpr uint8_t OP_SUB = 1;
static constexpr uint8_t OP_MUL = 2;
static constexpr uint8_t OP_DIV = 3;
static constexpr char OP_CHARS[4] = {'+', '-', '*', '/'};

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
    while ((i128)(r + 1) * (r + 1) <= (i128)x) ++r;
    while ((i128)r * r > (i128)x) --r;
    return r;
}

static inline size_t next_pow2(size_t n) {
    size_t p = 16;
    while (p < n) p <<= 1;
    return p;
}

// Fast open-addressing hash map for positive int64 keys (0 = empty).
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

// Strict internal self-verifier matching competition rules identically.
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

    for (i64 sv : p.starting_values) {
        mark_covered(sv);
    }

    const i128 vl = static_cast<i128>(p.value_limit);
    size_t approx_bytes = 2;  // "[]"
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

        // Exact serialized byte length per instruction: ["+",i,j,d] + optional comma
        approx_bytes += 9 + (ins.i >= 10 ? 2 : 1) + (ins.j >= 10 ? 2 : 1) + (ins.d >= 10 ? 2 : 1);
    }
    if (approx_bytes > MAX_PROGRAM_BYTES) return false;
    return remaining == 0;
}

// Guaranteed-valid adaptive power-of-two radix Horner fallback (mirrors BaselineSolver).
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
    std::vector<Instr> best = solve_binary_fallback(p, uncovered);
    if (uncovered.empty()) return {};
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

// ---------- Dictionary + R1/R2 + Backward Beam Search Engine ----------

struct R1Entry {
    uint8_t op;
    uint8_t ra;
    uint8_t rb;
};

struct R2Hit {
    bool found = false;
    uint16_t r1_idx = 0;  // s1 = r1[r1_idx]
    uint8_t op2 = 0;      // second op
    uint8_t src_a = 0;    // 0xFE means s1, otherwise dict reg
    uint8_t src_b = 0;    // 0xFE means s1, otherwise dict reg
};

static constexpr uint8_t REG_S1_SENTINEL = 0xFE;

// Compact residue hash table for 2-op steps: (m_idx, rem) -> slice of r_idx in D.
struct TwoOpTable {
    struct Slot {
        i64 rem;
        uint16_t offset;
        uint8_t count;
        uint8_t m_idx;  // 0xFF = empty
    };
    std::vector<Slot> slots;
    std::vector<uint8_t> r_indices;
    size_t mask = 0;

    static inline u64 hash_key(uint8_t m_idx, i64 rem) {
        return splitmix64(static_cast<u64>(rem) ^ (static_cast<u64>(m_idx) * 0x9e3779b97f4a7c15ULL));
    }

    void build(const std::vector<i64>& dvals, bool is_minus) {
        struct Raw {
            uint8_t m_idx;
            i64 rem;
            uint8_t r_idx;
        };
        std::vector<Raw> raw;
        const size_t K = dvals.size();
        raw.reserve(K * K);
        for (size_t mi = 0; mi < K; ++mi) {
            i64 m = dvals[mi];
            if (m < 2) continue;
            for (size_t ri = 0; ri < K; ++ri) {
                i64 r = dvals[ri];
                i64 rem = r % m;
                if (is_minus) rem = (rem == 0) ? 0 : (m - rem);
                raw.push_back({static_cast<uint8_t>(mi), rem, static_cast<uint8_t>(ri)});
            }
        }
        std::sort(raw.begin(), raw.end(), [](const Raw& a, const Raw& b) {
            if (a.m_idx != b.m_idx) return a.m_idx < b.m_idx;
            if (a.rem != b.rem) return a.rem < b.rem;
            return a.r_idx < b.r_idx;
        });

        r_indices.clear();
        r_indices.reserve(raw.size());

        // Count unique keys
        size_t uniq = 0;
        for (size_t i = 0; i < raw.size();) {
            size_t j = i + 1;
            while (j < raw.size() && raw[j].m_idx == raw[i].m_idx && raw[j].rem == raw[i].rem) ++j;
            ++uniq;
            i = j;
        }
        size_t cap = next_pow2(uniq * 2 + 16);
        slots.assign(cap, {0, 0, 0, 0xFF});
        mask = cap - 1;

        for (size_t i = 0; i < raw.size();) {
            size_t j = i + 1;
            while (j < raw.size() && raw[j].m_idx == raw[i].m_idx && raw[j].rem == raw[i].rem) ++j;
            uint16_t off = static_cast<uint16_t>(r_indices.size());
            for (size_t k = i; k < j; ++k) r_indices.push_back(raw[k].r_idx);
            uint8_t cnt = static_cast<uint8_t>(j - i);

            size_t idx = static_cast<size_t>(hash_key(raw[i].m_idx, raw[i].rem)) & mask;
            while (slots[idx].m_idx != 0xFF) idx = (idx + 1) & mask;
            slots[idx] = {raw[i].rem, off, cnt, raw[i].m_idx};
            i = j;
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

// Compact hash table for 3-op steps: (m_idx, rem) -> up to 2 best r1 indices.
// For '+': idx0 = largest v (< max_plus_v), idx1 = smallest v.
// For '-': idx0 = smallest v, idx1 = 2nd smallest v.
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
            if (s.m_idx != 0xFF) {
                size_t idx = static_cast<size_t>(hash_key(s.m_idx, s.rem)) & mask;
                while (slots[idx].m_idx != 0xFF) idx = (idx + 1) & mask;
                slots[idx] = s;
            }
        }
    }

    void insert_plus(uint8_t m_idx, i64 rem, uint16_t r1_idx, i64 v, const std::vector<i64>& r1_vals) {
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
                    if (v > r1_vals[s.idx0]) {
                        s.idx1 = s.idx0;
                        s.idx0 = r1_idx;
                    } else {
                        s.idx1 = r1_idx;
                    }
                } else {
                    if (v > r1_vals[s.idx0]) {
                        s.idx0 = r1_idx;
                    } else if (v < r1_vals[s.idx1]) {
                        s.idx1 = r1_idx;
                    }
                }
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    void insert_minus(uint8_t m_idx, i64 rem, uint16_t r1_idx, i64 v, const std::vector<i64>& r1_vals) {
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
                    if (v < r1_vals[s.idx0]) {
                        s.idx1 = s.idx0;
                        s.idx0 = r1_idx;
                    } else {
                        s.idx1 = r1_idx;
                    }
                } else {
                    if (v < r1_vals[s.idx0]) {
                        s.idx1 = s.idx0;
                        s.idx0 = r1_idx;
                    } else if (v < r1_vals[s.idx1]) {
                        s.idx1 = r1_idx;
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

enum StepKind : uint8_t {
    STEP_NONE = 0,
    STEP_DIV_M,      // fwd: s0 = src * m_reg            (1 op)
    STEP_SQRT,       // fwd: s0 = src * src              (1 op)
    STEP_HALF,       // fwd: s0 = src + src              (1 op)
    STEP_SUB_R,      // bwd: q = x - r; fwd: s0 = src + r_reg (1 op)
    STEP_ADD_R,      // bwd: q = x + r; fwd: s0 = src - r_reg (1 op)
    STEP_RSUB,       // bwd: q = r - x; fwd: s0 = r_reg - src (1 op)
    STEP_2OP_PLUS,   // bwd: q = (x - r)/m; fwd: s0 = src*m; s0 = s0+r (2 ops)
    STEP_2OP_MINUS,  // bwd: q = (x + r)/m; fwd: s0 = src*m; s0 = s0-r (2 ops)
    STEP_3OP_PLUS,   // bwd: q = (x - v)/m; fwd: s1=v; s0=src*m; s0=s0+s1 (3 ops)
    STEP_3OP_MINUS   // bwd: q = (x + v)/m; fwd: s1=v; s0=src*m; s0=s0-s1 (3 ops)
};

enum TermKind : uint8_t {
    TERM_NONE = 0,
    TERM_DICT,
    TERM_R1,
    TERM_R2
};

struct BeamNode {
    i64 val;
    int32_t parent;
    uint16_t aux_idx;  // r_reg for 1OP/2OP, r1_idx for 3OP
    uint8_t m_reg;
    uint8_t kind;
};

struct LayerItem {
    i64 val;
    int32_t nid;
};

struct SearchResult {
    bool found = false;
    int cost = 0;
    uint8_t dict_reg = 0;  // valid when found && cost == 0
    std::vector<Instr> ops;
};

struct DictBeamContext {
    const Puzzle& puzzle;
    i64 vl;
    int beam_w;
    int max_cost;

    uint8_t s0 = 0;
    uint8_t s1 = 0;
    uint8_t one_reg = 0;
    bool has_two_in_dict = false;
    i64 d_max = 1;
    i64 r1_max = 1;

    std::vector<i64> dvals;
    std::vector<uint8_t> dregs;
    std::vector<FastDiv> dfast;
    std::vector<uint8_t> cache_regs;
    std::vector<uint8_t> m_ge2_indices;
    std::vector<uint8_t> m_ge16_indices;
    std::vector<Instr> init_ops;

    FlatValMap<uint8_t> dict_map;      // val -> dict_reg
    FlatValMap<uint16_t> r1_map;       // val -> r1_idx
    std::vector<i64> r1_vals;
    std::vector<R1Entry> r1_entries;

    TwoOpTable two_plus;
    TwoOpTable two_minus;
    ThreeOpTable three_plus;
    ThreeOpTable three_minus;

    // Reusable search buffers
    GenValSet expanded_set;
    std::vector<BeamNode> pool;
    std::vector<std::vector<LayerItem>> layers;

    DictBeamContext(const Puzzle& p, int bw, int mc)
        : puzzle(p), vl(p.value_limit), beam_w(bw), max_cost(mc) {
        expanded_set.init(32768);
        layers.resize(static_cast<size_t>(max_cost) + 1);
    }

    bool build_dictionary(int target_K, i64 max_d, const std::vector<i64>& uncovered_sorted) {
        const int R = puzzle.registers;
        const int n_sv = static_cast<int>(puzzle.starting_values.size());
        if (R < 4) return false;

        dict_map.init(64);
        dvals.clear();
        dregs.clear();
        init_ops.clear();

        bool reg_taken[64];
        std::memset(reg_taken, 0, sizeof(reg_taken));

        // Keep unique starting values in their initial register indices.
        for (int idx = 0; idx < n_sv; ++idx) {
            i64 v = puzzle.starting_values[idx];
            if (dict_map.insert_if_absent(v, static_cast<uint8_t>(idx))) {
                dvals.push_back(v);
                dregs.push_back(static_cast<uint8_t>(idx));
                reg_taken[idx] = true;
            }
        }

        // Collect free registers: prefer indices >= n_sv first, then duplicate sv slots.
        std::vector<uint8_t> free_regs;
        for (int r = n_sv; r < R; ++r) {
            if (!reg_taken[r]) free_regs.push_back(static_cast<uint8_t>(r));
        }
        for (int r = 0; r < n_sv; ++r) {
            if (!reg_taken[r]) free_regs.push_back(static_cast<uint8_t>(r));
        }

        const bool has_one = (dict_map.find(1) != nullptr);
        size_t need_free = (has_one ? 2 : 3);
        if (free_regs.size() < need_free) return false;

        // Reserve s0 and s1 from the end of free_regs (disjoint from dict and cache).
        s1 = free_regs.back();
        free_regs.pop_back();
        s0 = free_regs.back();
        free_regs.pop_back();

        size_t free_ptr = 0;
        if (has_one) {
            one_reg = *dict_map.find(1);
        } else {
            // Emit ["/", 0, 0, reg_one] before any register in 0..n_sv-1 is overwritten.
            one_reg = free_regs[free_ptr++];
            init_ops.push_back({OP_DIV, 0, 0, one_reg});
            dict_map.insert_if_absent(1, one_reg);
            dvals.push_back(1);
            dregs.push_back(one_reg);
        }

        int max_possible_K = static_cast<int>(dvals.size() + (free_regs.size() - free_ptr));
        int eff_K = std::min(target_K, max_possible_K);
        int n_add = std::max(0, eff_K - static_cast<int>(dvals.size()));

        i64 L = std::min(vl, max_d);
        if (L >= 2 && n_add > 0) {
            // Uncovered lookup helper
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

                const size_t cur_n = dvals.size();
                auto consider = [&](i64 val, uint8_t op, uint8_t ra, uint8_t rb) {
                    if (val < 1 || val > vl) return;
                    if (dict_map.find(val) != nullptr) return;
                    double score = std::fabs(std::log(static_cast<double>(val)) - log_target);
                    if (target_scale >= 16.0) {
                        if ((val & 1LL) == 0) score += 0.12;
                        if ((val % 3) == 0) score += 0.04;
                        if ((val % 5) == 0) score += 0.02;
                        for (size_t k = 0; k < cur_n; ++k) {
                            i64 dk = dvals[k];
                            if (dk >= 16 && (val % dk == 0 || (val >= 16 && dk % val == 0))) {
                                score += 0.05;
                                break;
                            }
                        }
                    }
                    if (score < 0.45 && is_uncovered(val)) {
                        score -= 0.30;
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
                    const i64 a = dvals[i];
                    const uint8_t ra = dregs[i];
                    for (size_t j = i; j < cur_n; ++j) {
                        const i64 b = dvals[j];
                        const uint8_t rb = dregs[j];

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
                uint8_t dest_reg = free_regs[free_ptr++];
                best_ins.d = dest_reg;
                init_ops.push_back(best_ins);
                dict_map.insert_if_absent(best_val, dest_reg);
                dvals.push_back(best_val);
                dregs.push_back(dest_reg);
            }
        }

        // Remaining free registers become rolling target cache_regs.
        cache_regs.clear();
        while (free_ptr < free_regs.size()) {
            cache_regs.push_back(free_regs[free_ptr++]);
        }

        // Sort (dvals, dregs) ascending by value for fast early-exit loops.
        std::vector<std::pair<i64, uint8_t>> dpairs(dvals.size());
        for (size_t i = 0; i < dvals.size(); ++i) dpairs[i] = {dvals[i], dregs[i]};
        std::sort(dpairs.begin(), dpairs.end());
        m_ge2_indices.clear();
        m_ge16_indices.clear();
        dfast.resize(dpairs.size());
        has_two_in_dict = false;
        d_max = 1;
        for (size_t i = 0; i < dpairs.size(); ++i) {
            dvals[i] = dpairs[i].first;
            dregs[i] = dpairs[i].second;
            dfast[i].init(dvals[i]);
            if (dvals[i] > d_max) d_max = dvals[i];
            if (dvals[i] == 2) has_two_in_dict = true;
            if (dvals[i] >= 2) m_ge2_indices.push_back(static_cast<uint8_t>(i));
            if (dvals[i] >= 16) m_ge16_indices.push_back(static_cast<uint8_t>(i));
        }

        build_r1_and_tables(uncovered_sorted.empty() ? vl : uncovered_sorted.back());
        return true;
    }

    void build_r1_and_tables(i64 max_target) {
        const size_t K = dvals.size();
        r1_vals.clear();
        r1_entries.clear();
        r1_map.init(K * K * 2 + 64);
        r1_max = 0;

        auto add_r1 = [&](i64 val, uint8_t op, uint8_t ra, uint8_t rb) {
            if (val < 1 || val > vl) return;
            if (dict_map.find(val) != nullptr) return;
            if (r1_vals.size() >= 65500) return;
            uint16_t idx = static_cast<uint16_t>(r1_vals.size());
            if (r1_map.insert_if_absent(val, idx)) {
                r1_vals.push_back(val);
                r1_entries.push_back({op, ra, rb});
                if (val > r1_max) r1_max = val;
            }
        };

        for (size_t i = 0; i < K; ++i) {
            const i64 a = dvals[i];
            const uint8_t ra = dregs[i];
            for (size_t j = i; j < K; ++j) {
                const i64 b = dvals[j];
                const uint8_t rb = dregs[j];

                i128 s = static_cast<i128>(a) + static_cast<i128>(b);
                if (s <= static_cast<i128>(vl)) add_r1(static_cast<i64>(s), OP_ADD, ra, rb);

                i128 p = static_cast<i128>(a) * static_cast<i128>(b);
                if (p <= static_cast<i128>(vl)) add_r1(static_cast<i64>(p), OP_MUL, ra, rb);

                if (b > a) {
                    add_r1(b - a, OP_SUB, rb, ra);
                }
                if (a >= 2 && b > a && (b % a) == 0) {
                    add_r1(b / a, OP_DIV, rb, ra);
                }
            }
        }

        // Build 2-op residue buckets for all m >= 2 in D.
        two_plus.build(dvals, false);
        two_minus.build(dvals, true);

        // Build 3-op residue hash tables for m >= 16 in D and v in R1.
        const size_t est = std::max<size_t>(1024, m_ge16_indices.size() * r1_vals.size());
        const size_t init_cap = std::min<size_t>(est * 2, 131072);
        three_plus.init(init_cap);
        three_minus.init(init_cap);

        const i64 max_plus_v = std::max<i64>(max_target, 10000000LL);
        for (uint8_t mi : m_ge16_indices) {
            const i64 m = dvals[mi];
            for (size_t vi = 0; vi < r1_vals.size(); ++vi) {
                const i64 v = r1_vals[vi];
                const i64 rem = v % m;
                const uint16_t r1_idx = static_cast<uint16_t>(vi);
                if (v < max_plus_v) {
                    three_plus.insert_plus(mi, rem, r1_idx, v, r1_vals);
                }
                const i64 neg_rem = (rem == 0) ? 0 : (m - rem);
                three_minus.insert_minus(mi, neg_rem, r1_idx, v, r1_vals);
            }
        }
    }

    // On-the-fly R2(x) check: returns whether x is reachable in 2 ops from D.
    R2Hit check_r2(i64 x) const {
        R2Hit hit;
        if (r1_max == 0) return hit;
        const i128 vl128 = static_cast<i128>(vl);
        const i128 x128 = static_cast<i128>(x);
        const i128 r1m128 = static_cast<i128>(r1_max);
        const i128 max_mul_reach = r1m128 * static_cast<i128>(d_max);
        const i128 max_sq_reach = r1m128 * r1m128;

        // Fast global reject when x is beyond every possible R2 value.
        if (x128 > max_mul_reach && x128 > max_sq_reach && x128 > r1m128 + static_cast<i128>(d_max)) {
            return hit;
        }

        // Self-ops on v in R1: x = v + v or x = v * v
        if ((x & 1LL) == 0 && x >= 2 && (x >> 1) <= r1_max) {
            if (const uint16_t* p = r1_map.find(x >> 1)) {
                hit = {true, *p, OP_ADD, REG_S1_SENTINEL, REG_S1_SENTINEL};
                return hit;
            }
        }
        if (x >= 4 && x128 <= max_sq_reach) {
            i64 r = exact_isqrt(x);
            if (r <= r1_max && static_cast<i128>(r) * r == x128) {
                if (const uint16_t* p = r1_map.find(r)) {
                    hit = {true, *p, OP_MUL, REG_S1_SENTINEL, REG_S1_SENTINEL};
                    return hit;
                }
            }
        }

        const size_t K = dvals.size();
        const bool can_add_sub_div = (x128 <= r1m128 + static_cast<i128>(d_max)) || (x < d_max);

        for (size_t i = 0; i < K; ++i) {
            const i64 c = dvals[i];
            const uint8_t rc = dregs[i];

            if (can_add_sub_div) {
                // 1. x = v + c  => v = x - c
                if (x > c && (x - c) <= r1_max) {
                    if (const uint16_t* p = r1_map.find(x - c)) {
                        hit = {true, *p, OP_ADD, REG_S1_SENTINEL, rc};
                        return hit;
                    }
                }
                // 2. x = v - c  => v = x + c <= min(vl, r1_max)
                if (x128 + static_cast<i128>(c) <= r1m128 && x128 + static_cast<i128>(c) <= vl128) {
                    if (const uint16_t* p = r1_map.find(x + c)) {
                        hit = {true, *p, OP_SUB, REG_S1_SENTINEL, rc};
                        return hit;
                    }
                }
                // 3. x = c - v  => v = c - x
                if (c > x && (c - x) <= r1_max) {
                    if (const uint16_t* p = r1_map.find(c - x)) {
                        hit = {true, *p, OP_SUB, rc, REG_S1_SENTINEL};
                        return hit;
                    }
                }
                // 5. x = v / c  => v = x * c <= min(vl, r1_max) (c >= 2)
                if (c >= 2) {
                    i128 xc = x128 * static_cast<i128>(c);
                    if (xc <= r1m128 && xc <= vl128) {
                        if (const uint16_t* p = r1_map.find(static_cast<i64>(xc))) {
                            hit = {true, *p, OP_DIV, REG_S1_SENTINEL, rc};
                            return hit;
                        }
                    }
                }
                // 6. x = c / v  => v = c / x (exact, c > x)
                if (c > x && (c % x) == 0) {
                    i64 v = c / x;
                    if (v <= r1_max) {
                        if (const uint16_t* p = r1_map.find(v)) {
                            hit = {true, *p, OP_DIV, rc, REG_S1_SENTINEL};
                            return hit;
                        }
                    }
                }
            }
            // 4. x = v * c  => v = x / c (exact, c >= 2)
            if (c >= 2 && x >= c && x128 <= r1m128 * static_cast<i128>(c)) {
                i64 q, rem;
                dfast[i].divmod(x, q, rem);
                if (rem == 0 && q <= r1_max) {
                    if (const uint16_t* p = r1_map.find(q)) {
                        hit = {true, *p, OP_MUL, REG_S1_SENTINEL, rc};
                        return hit;
                    }
                }
            }
        }
        return hit;
    }

    inline void emit_r1(uint16_t r1_idx, uint8_t dest, std::vector<Instr>& out) const {
        const R1Entry& e = r1_entries[r1_idx];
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

        // Fast exact terminal checks at root (cost 0, 1, 2).
        if (val <= d_max) {
            if (const uint8_t* dr = dict_map.find(val)) {
                res.found = true;
                res.cost = 0;
                res.dict_reg = *dr;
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
        uint8_t best_term_dreg = 0;
        uint16_t best_term_r1 = 0;
        R2Hit best_term_r2;

        expanded_set.clear();
        pool.clear();
        std::vector<i64> layer_cap(static_cast<size_t>(eff_max_cost) + 1, std::numeric_limits<i64>::max());
        for (int g = 0; g <= eff_max_cost; ++g) layers[g].clear();

        pool.push_back({val, -1, 0, 0, STEP_NONE});
        layers[0].push_back({val, 0});

        const i128 vl128 = static_cast<i128>(vl);
        const size_t K = dvals.size();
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

            // Check O(1) D / R1 terminal hits immediately so beam pruning never drops them.
            if (q <= d_max) {
                if (const uint8_t* dr = dict_map.find(q)) {
                    int32_t nid = static_cast<int32_t>(pool.size());
                    pool.push_back({q, parent_idx, aux_idx, m_reg, static_cast<uint8_t>(kind)});
                    best_total = next_g;
                    best_node = nid;
                    best_term = TERM_DICT;
                    best_term_dreg = *dr;
                    return;
                }
            }
            if (next_g + 1 < best_total && q <= r1_max) {
                if (const uint16_t* r1p = r1_map.find(q)) {
                    int32_t nid = static_cast<int32_t>(pool.size());
                    pool.push_back({q, parent_idx, aux_idx, m_reg, static_cast<uint8_t>(kind)});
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

            int32_t nid = static_cast<int32_t>(pool.size());
            pool.push_back({q, parent_idx, aux_idx, m_reg, static_cast<uint8_t>(kind)});
            layers[next_g].push_back({q, nid});
            if (layers[next_g].size() >= compact_thresh) {
                compact_layer(next_g);
            }
        };

        for (int g = 0; g < eff_max_cost; ++g) {
            if (g + 1 >= best_total) break;
            auto& cur = layers[g];
            if (cur.empty()) continue;

            // Prune layer g to eff_beam_w smallest unique values not expanded in earlier layers.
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

                // Iterate m from LARGEST to SMALLEST so layer_cap tightens fast and skips hopeless small m.
                const bool do_g2 = (g2 < best_total);
                const bool do_g3 = (g3 < best_total);
                const i64 cap2 = (g2 <= eff_max_cost) ? std::max(layer_cap[g2], r1_max + 1) : 0;
                const i64 cap3 = (g3 <= eff_max_cost) ? std::max(layer_cap[g3], r1_max + 1) : 0;

                for (int idx_m = static_cast<int>(m_ge2_indices.size()) - 1; idx_m >= 0; --idx_m) {
                    const uint8_t mi = m_ge2_indices[static_cast<size_t>(idx_m)];
                    const i64 m = dvals[mi];
                    const uint8_t mreg = dregs[mi];
                    i64 q_exact, rem;
                    dfast[mi].divmod(x, q_exact, rem);

                    // 1-op exact x / m
                    if (rem == 0 && q_exact >= 1 && g1 < best_total) {
                        push_child(g1, q_exact, nid, 0, mreg, STEP_DIV_M);
                    }

                    // 2-op steps: x = q * m +- r
                    if (do_g2 && g2 < best_total) {
                        const bool can_2p = (x > m) && (x <= d_max || (q_exact - (d_max / m) - 1) < cap2);
                        if (can_2p) {
                            if (const auto* slot = two_plus.find(mi, rem)) {
                                for (uint8_t k = 0; k < slot->count; ++k) {
                                    uint8_t ri = two_plus.r_indices[slot->offset + k];
                                    i64 r = dvals[ri];
                                    if (x > r) {
                                        i64 q, rr;
                                        dfast[mi].divmod(x - r, q, rr);
                                        if (q >= 1 && q < x) {
                                            push_child(g2, q, nid, dregs[ri], mreg, STEP_2OP_PLUS);
                                        }
                                    }
                                }
                            }
                        }
                        if (q_exact < cap2) {
                            if (const auto* slot = two_minus.find(mi, rem)) {
                                for (uint8_t k = 0; k < slot->count; ++k) {
                                    uint8_t ri = two_minus.r_indices[slot->offset + k];
                                    i64 r = dvals[ri];
                                    if (static_cast<i128>(x) + static_cast<i128>(r) <= vl128) {
                                        i64 q, rr;
                                        dfast[mi].divmod(x + r, q, rr);
                                        if (q >= 1 && q < x) {
                                            push_child(g2, q, nid, dregs[ri], mreg, STEP_2OP_MINUS);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 3-op steps: x = q * m +- v (m >= 16, v in R1)
                    if (do_g3 && m >= 16 && g3 < best_total) {
                        const bool can_3p = (x > m) && (x <= r1_max || (q_exact - (r1_max / m) - 1) < cap3);
                        if (can_3p) {
                            if (const auto* slot = three_plus.find(mi, rem)) {
                                uint16_t idxs[2] = {slot->idx0, slot->idx1};
                                for (int k = 0; k < 2; ++k) {
                                    uint16_t vi = idxs[k];
                                    if (vi == 0xFFFF) break;
                                    i64 v = r1_vals[vi];
                                    if (x > v) {
                                        i64 q, rr;
                                        dfast[mi].divmod(x - v, q, rr);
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
                                    i64 v = r1_vals[vi];
                                    if (static_cast<i128>(x) + static_cast<i128>(v) <= vl128) {
                                        i64 q, rr;
                                        dfast[mi].divmod(x + v, q, rr);
                                        if (q >= 1 && q < x) {
                                            push_child(g3, q, nid, vi, mreg, STEP_3OP_MINUS);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Remaining 1-op steps: half, isqrt, and x +- r (for x <= 10^7)
                if (g1 < best_total) {
                    if (!has_two_in_dict && (x & 1LL) == 0 && x >= 2) {
                        push_child(g1, x >> 1, nid, 0, 0, STEP_HALF);
                    }
                    if (x >= 4) {
                        i64 sr = exact_isqrt(x);
                        if (static_cast<i128>(sr) * sr == static_cast<i128>(x)) {
                            push_child(g1, sr, nid, 0, 0, STEP_SQRT);
                        }
                    }
                    if (x <= 10000000LL) {
                        for (size_t ri = 0; ri < K; ++ri) {
                            const i64 r = dvals[ri];
                            const uint8_t rreg = dregs[ri];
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
        for (int32_t cur = best_node; cur != -1; cur = pool[cur].parent) {
            path.push_back(cur);
        }

        res.ops.clear();
        res.ops.reserve(static_cast<size_t>(best_total));
        uint8_t src_reg = s0;

        if (best_term == TERM_DICT) {
            src_reg = best_term_dreg;
        } else if (best_term == TERM_R1) {
            emit_r1(best_term_r1, s0, res.ops);
            src_reg = s0;
        } else if (best_term == TERM_R2) {
            emit_r2(best_term_r2, s0, res.ops);
            src_reg = s0;
        }

        // path[0] is terminal; path.back() is root (STEP_NONE).
        for (size_t p = 0; p + 1 < path.size(); ++p) {
            const BeamNode& node = pool[path[p]];
            switch (static_cast<StepKind>(node.kind)) {
                case STEP_DIV_M:
                    res.ops.push_back({OP_MUL, src_reg, node.m_reg, s0});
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
                    emit_r1(node.aux_idx, s1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, node.m_reg, s0});
                    res.ops.push_back({OP_ADD, s0, s1, s0});
                    break;
                case STEP_3OP_MINUS:
                    emit_r1(node.aux_idx, s1, res.ops);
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

    std::vector<Instr> solve_targets(const std::vector<i64>& uncovered_sorted, size_t max_total_ops) {
        std::vector<Instr> prog = init_ops;
        if (prog.size() >= max_total_ops) return {};

        // Track live register values so we know if an intermediate covers a future target.
        i64 sim_regs[64];
        std::memset(sim_regs, 0, sizeof(sim_regs));
        for (size_t i = 0; i < puzzle.starting_values.size(); ++i) {
            sim_regs[i] = puzzle.starting_values[i];
        }

        std::vector<uint8_t> covered(uncovered_sorted.size(), 0);
        auto mark_val = [&](i64 v) {
            auto it = std::lower_bound(uncovered_sorted.begin(), uncovered_sorted.end(), v);
            if (it != uncovered_sorted.end() && *it == v) {
                covered[static_cast<size_t>(it - uncovered_sorted.begin())] = 1;
            }
        };

        auto sim_and_mark = [&](const Instr& ins) {
            i64 a = sim_regs[ins.i];
            i64 b = sim_regs[ins.j];
            i64 r = 0;
            if (ins.op == OP_ADD) r = a + b;
            else if (ins.op == OP_SUB) r = a - b;
            else if (ins.op == OP_MUL) r = a * b;
            else r = a / b;
            sim_regs[ins.d] = r;
            mark_val(r);
        };
        for (const auto& ins : init_ops) sim_and_mark(ins);

        const size_t C = cache_regs.size();
        std::vector<i64> cache_vals(C, 0);
        size_t cache_pos = 0;
        const i128 vl128 = static_cast<i128>(vl);

        struct DeltaCand {
            i64 delta;
            uint8_t p_reg;
            uint8_t kind;   // 0=delta, 1=exact_mul, 2=exact_div, 3=scaled_delta
            uint8_t m_reg;  // for scaled_delta
            bool t_gt;      // true if T > P (or T > P*m)
            int extra_ops;  // 1 or 2
        };
        std::vector<DeltaCand> cands;

        for (size_t ti = 0; ti < uncovered_sorted.size(); ++ti) {
            if (covered[ti]) continue;
            // Exact branch-and-bound: even 1 op per remaining uncovered target would not beat max_total_ops.
            if (prog.size() >= max_total_ops) return {};
            const i64 T = uncovered_sorted[ti];

            // Already in D? (Should already be covered, but double-check.)
            if (dict_map.find(T) != nullptr) {
                covered[ti] = 1;
                continue;
            }

            std::vector<Instr> best_ops;
            int best_cost = std::numeric_limits<int>::max();

            // 1. Direct search(T)
            SearchResult direct = search(T, max_cost);
            if (direct.found) {
                best_cost = direct.cost;
                best_ops = std::move(direct.ops);
            }

            // 2. Cache linking against all populated cache_regs
            if (C > 0 && best_cost > 1) {
                cands.clear();
                bool hit_one_op = false;

                for (size_t ci = 0; ci < C && !hit_one_op; ++ci) {
                    const i64 P = cache_vals[ci];
                    if (P == 0) continue;
                    const uint8_t preg = cache_regs[ci];

                    // Quick 1-op self checks: T == 2*P or T == P*P
                    if (static_cast<i128>(P) + static_cast<i128>(P) == static_cast<i128>(T)) {
                        best_cost = 1;
                        best_ops = {{OP_ADD, preg, preg, s0}};
                        hit_one_op = true;
                        break;
                    }
                    if (static_cast<i128>(P) * static_cast<i128>(P) == static_cast<i128>(T)) {
                        best_cost = 1;
                        best_ops = {{OP_MUL, preg, preg, s0}};
                        hit_one_op = true;
                        break;
                    }

                    // Delta: |T - P|
                    {
                        bool t_gt = (T > P);
                        i64 delta = t_gt ? (T - P) : (P - T);
                        if (delta > 0) {
                            if (const uint8_t* dr = dict_map.find(delta)) {
                                best_cost = 1;
                                best_ops = {{t_gt ? OP_ADD : OP_SUB, preg, *dr, s0}};
                                hit_one_op = true;
                                break;
                            }
                            cands.push_back({delta, preg, 0, 0, t_gt, 1});
                        }
                    }

                    // Exact multiple: T % P == 0
                    if (T > P && (T % P) == 0) {
                        i64 q = T / P;
                        if (const uint8_t* dr = dict_map.find(q)) {
                            best_cost = 1;
                            best_ops = {{OP_MUL, preg, *dr, s0}};
                            hit_one_op = true;
                            break;
                        }
                        cands.push_back({q, preg, 1, 0, true, 1});
                    }
                    // Exact divisor: P % T == 0
                    if (P > T && (P % T) == 0) {
                        i64 q = P / T;
                        if (const uint8_t* dr = dict_map.find(q)) {
                            best_cost = 1;
                            best_ops = {{OP_DIV, preg, *dr, s0}};
                            hit_one_op = true;
                            break;
                        }
                        cands.push_back({q, preg, 2, 0, false, 1});
                    }

                    // Scaled delta: P * m +- delta for m in D (m >= 2), P*m <= vl, |T - P*m| < T/2
                    const i64 half_T = T / 2;
                    for (uint8_t mi : m_ge2_indices) {
                        const i64 m = dvals[mi];
                        i128 pm128 = static_cast<i128>(P) * static_cast<i128>(m);
                        if (pm128 > vl128) break;  // dvals is sorted ascending!
                        const i64 pm = static_cast<i64>(pm128);
                        if (pm == T) {
                            best_cost = 1;
                            best_ops = {{OP_MUL, preg, dregs[mi], s0}};
                            hit_one_op = true;
                            break;
                        }
                        bool t_gt = (T > pm);
                        i64 delta = t_gt ? (T - pm) : (pm - T);
                        if (delta < half_T) {
                            if (const uint8_t* dr = dict_map.find(delta)) {
                                if (2 < best_cost) {
                                    best_cost = 2;
                                    best_ops = {
                                        {OP_MUL, preg, dregs[mi], s1},
                                        {t_gt ? OP_ADD : OP_SUB, s1, *dr, s0},
                                    };
                                }
                            } else {
                                cands.push_back({delta, preg, 3, dregs[mi], t_gt, 2});
                            }
                        }
                    }
                }

                if (!hit_one_op && !cands.empty()) {
                    // Sort smallest deltas first and deduplicate identical deltas.
                    std::sort(cands.begin(), cands.end(), [](const DeltaCand& a, const DeltaCand& b) {
                        if (a.delta != b.delta) return a.delta < b.delta;
                        return a.extra_ops < b.extra_ops;
                    });

                    auto emit_cand = [&](const DeltaCand& c, std::vector<Instr>&& sub_ops) {
                        if (c.kind == 0) {
                            sub_ops.push_back({c.t_gt ? OP_ADD : OP_SUB, c.p_reg, s0, s0});
                        } else if (c.kind == 1) {
                            sub_ops.push_back({OP_MUL, c.p_reg, s0, s0});
                        } else if (c.kind == 2) {
                            sub_ops.push_back({OP_DIV, c.p_reg, s0, s0});
                        } else {
                            sub_ops.push_back({OP_MUL, c.p_reg, c.m_reg, s1});
                            sub_ops.push_back({c.t_gt ? OP_ADD : OP_SUB, s1, s0, s0});
                        }
                        best_cost = static_cast<int>(sub_ops.size());
                        best_ops = std::move(sub_ops);
                    };

                    // Pass 1: O(1) R1/R2 check (budget <= 2) on ALL unique delta candidates.
                    i64 prev_d = -1;
                    for (const auto& c : cands) {
                        if (c.delta == prev_d) continue;
                        prev_d = c.delta;
                        int fast_budget = std::min(2, best_cost - c.extra_ops - 1);
                        if (fast_budget < 1) continue;
                        SearchResult sr = search(c.delta, fast_budget);
                        if (sr.found && sr.cost + c.extra_ops < best_cost) {
                            emit_cand(c, std::move(sr.ops));
                        }
                    }

                    // Pass 2: Full beam search only on the top-4 smallest promising deltas (< T/2 or exact div).
                    int beam_tries = 0;
                    prev_d = -1;
                    const i64 half_T = T / 2;
                    for (const auto& c : cands) {
                        if (c.delta == prev_d) continue;
                        prev_d = c.delta;
                        if (c.kind == 0 && c.delta >= half_T) continue;
                        int budget = std::min(max_cost, best_cost - c.extra_ops - 1);
                        if (budget <= 2) continue;
                        if (beam_tries >= 4) break;
                        ++beam_tries;
                        SearchResult sr = search(c.delta, budget, std::min(beam_w, 200));
                        if (sr.found && sr.cost + c.extra_ops < best_cost) {
                            emit_cand(c, std::move(sr.ops));
                        }
                    }
                }
            }

            // Per-target fallback if no beam path succeeded within max_cost.
            if (best_ops.empty()) {
                build_binary_into_s0(T, best_ops);
            }

            // Write T directly into cache_regs[cache_pos] at 0 extra op cost when C > 0.
            if (C > 0 && !best_ops.empty()) {
                uint8_t dest = cache_regs[cache_pos];
                best_ops.back().d = dest;
                cache_vals[cache_pos] = T;
                cache_pos = (cache_pos + 1) % C;
            }

            for (const auto& ins : best_ops) {
                prog.push_back(ins);
                sim_and_mark(ins);
            }
        }

        return prog;
    }
};

static std::vector<Instr> solve_puzzle(const Puzzle& p) {
    // Compute sorted unique uncovered targets.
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

    const int R = p.registers;
    const bool has_one = std::binary_search(sv_sorted.begin(), sv_sorted.end(), 1LL);
    const int min_K = static_cast<int>(sv_sorted.size()) + (has_one ? 0 : 1);
    const int max_K = R - 2;
    if (R < 4 || min_K > max_K) {
        return best_prog;
    }

    const i64 max_t = uncovered.back();
    const int n_unc = static_cast<int>(uncovered.size());

    // Build compact adaptive (K, max_d) grid.
    std::vector<int> k_list;
    std::vector<i64> max_d_list;

    if (max_t <= 1000000LL) {
        int raw_k[] = {min_K, min_K + 3, 12, 20, 28, 36};
        for (int k : raw_k) {
            int ck = std::max(min_K, std::min(max_K, k));
            k_list.push_back(ck);
        }
        if (max_t <= 1000LL) {
            max_d_list.push_back(std::min(p.value_limit, std::max<i64>(16, max_t)));
        } else if (max_t <= 100000LL) {
            max_d_list.push_back(std::min(p.value_limit, std::max<i64>(1000, max_t / 4)));
            max_d_list.push_back(std::min(p.value_limit, max_t));
        } else {
            max_d_list.push_back(std::min(p.value_limit, 15000LL));
            max_d_list.push_back(std::min(p.value_limit, 150000LL));
            max_d_list.push_back(std::min(p.value_limit, max_t));
        }
    } else {
        if (n_unc <= 6) {
            int raw_k[] = {min_K + 4, 16, 24, 32, 40};
            for (int k : raw_k) k_list.push_back(std::max(min_K, std::min(max_K, k)));
        } else {
            int raw_k[] = {28, 36, 40, 44, 46};
            for (int k : raw_k) k_list.push_back(std::max(min_K, std::min(max_K, k)));
        }
        max_d_list.push_back(std::min(p.value_limit, 150000LL));
        max_d_list.push_back(std::min(p.value_limit, 1500000LL));
    }

    std::sort(k_list.begin(), k_list.end());
    k_list.erase(std::unique(k_list.begin(), k_list.end()), k_list.end());
    std::sort(max_d_list.begin(), max_d_list.end());
    max_d_list.erase(std::unique(max_d_list.begin(), max_d_list.end()), max_d_list.end());

    // For large targets, sweep largest K and largest max_d first to tighten branch-and-bound immediately.
    if (max_t > 1000000LL) {
        std::reverse(k_list.begin(), k_list.end());
        std::reverse(max_d_list.begin(), max_d_list.end());
    }

    const int beam_w = 400;
    const int max_cost = 18;

    DictBeamContext ctx(p, beam_w, max_cost);
    for (i64 max_d : max_d_list) {
        for (int K : k_list) {
            if (!ctx.build_dictionary(K, max_d, uncovered)) continue;
            size_t cap_ops = has_best ? best_prog.size() : static_cast<size_t>(MAX_INSTRUCTIONS + 1);
            std::vector<Instr> cand = ctx.solve_targets(uncovered, cap_ops);
            if (!cand.empty() && (!has_best || cand.size() < best_prog.size()) && verify_program(p, cand)) {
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
