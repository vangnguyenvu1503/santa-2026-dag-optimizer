// OpenMP-parallel C++17 Relation-DAG + Smooth-Factor solver for Santa 2026 (Solver #2: cpp_rel_dag).
// Compiled with: g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/rel_dag_solver.cpp -o bin/rel_dag_solver.exe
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
#include <numeric>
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

static constexpr uint8_t OP_ADD = 0;
static constexpr uint8_t OP_SUB = 1;
static constexpr uint8_t OP_MUL = 2;
static constexpr uint8_t OP_DIV = 3;
static constexpr char OP_CHARS[4] = {'+', '-', '*', '/'};
static constexpr uint8_t REG_S1_SENTINEL = 0xFE;

// All 168 primes <= 1000 for fast smooth trial division and segmented sieving.
static constexpr int NUM_PRIMES_1000 = 168;
static constexpr int PRIMES_1000[NUM_PRIMES_1000] = {
    2,   3,   5,   7,   11,  13,  17,  19,  23,  29,  31,  37,  41,  43,  47,  53,  59,  61,
    67,  71,  73,  79,  83,  89,  97,  101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
    157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251,
    257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347, 349, 353, 359,
    367, 373, 379, 383, 389, 397, 401, 409, 419, 421, 431, 433, 439, 443, 449, 457, 461, 463,
    467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593,
    599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701,
    709, 719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797, 809, 811, 821, 823, 827,
    829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911, 919, 929, 937, 941, 947, 953,
    967, 971, 977, 983, 991, 997
};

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

static inline size_t next_pow2(size_t n) {
    size_t p = 16;
    while (p < n) p <<= 1;
    return p;
}

// Fast 64-bit unsigned division/modulo for x < 2^62 and m >= 2 using __uint128_t.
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
                insert_or_assign(old_keys[i], old_vals[i]);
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

        approx_bytes += 9 + (ins.i >= 10 ? 2 : 1) + (ins.j >= 10 ? 2 : 1) + (ins.d >= 10 ? 2 : 1);
    }
    if (approx_bytes > MAX_PROGRAM_BYTES) return false;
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

// ---------- MiniBeam: Compact Base Dictionary + R1/R2/R1opR1 + Smooth + Memoized Beam ----------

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

struct R1OpR1Hit {
    bool found = false;
    uint16_t idx_a = 0;
    uint16_t idx_b = 0;
    uint8_t op = 0;
};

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
                    if (v > r1_vals[s.idx0]) s.idx0 = r1_idx;
                    else if (v < r1_vals[s.idx1]) s.idx1 = r1_idx;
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
    STEP_DIV_M,
    STEP_SQRT,
    STEP_HALF,
    STEP_SUB_R,
    STEP_ADD_R,
    STEP_RSUB,
    STEP_2OP_PLUS,
    STEP_2OP_MINUS,
    STEP_3OP_PLUS,
    STEP_3OP_MINUS
};

enum TermKind : uint8_t {
    TERM_NONE = 0,
    TERM_DICT,
    TERM_R1,
    TERM_R2,
    TERM_R1_OP_R1
};

struct BeamNode {
    i64 val;
    int32_t parent;
    uint16_t aux_idx;
    uint8_t m_reg;
    uint8_t kind;
};

struct LayerItem {
    i64 val;
    int32_t nid;
};

struct MemoEntry {
    uint32_t ops_offset = 0;
    uint16_t ops_len = 0;
    uint16_t cost = 0xFFFF;
    uint8_t dict_reg = 0;
    uint8_t max_budget_tried = 0;
    bool found = false;
};

struct MiniBeam {
    const Puzzle& puzzle;
    i64 vl;

    uint8_t s0 = 0;
    uint8_t s1 = 0;
    uint8_t one_reg = 0;
    bool has_two_in_dict = false;
    bool is_dict_reg[64];
    i64 d_max = 1;
    i64 r1_max = 0;

    std::vector<i64> dvals;
    std::vector<uint8_t> dregs;
    std::vector<FastDiv> dfast;
    std::vector<uint8_t> pool_regs;
    std::vector<uint8_t> m_ge2_indices;
    std::vector<uint8_t> m_ge8_indices;
    std::vector<Instr> init_ops;

    FlatValMap<uint8_t> dict_map;
    FlatValMap<uint16_t> r1_map;
    std::vector<i64> r1_vals;
    std::vector<R1Entry> r1_entries;

    TwoOpTable two_plus;
    TwoOpTable two_minus;
    ThreeOpTable three_plus;
    ThreeOpTable three_minus;

    // Memoization cache: x -> (cost, ops_slice in memo_ops_pool)
    FlatValMap<MemoEntry> memo;
    std::vector<Instr> memo_ops_pool;

    // Reusable beam buffers (per MiniBeam instance)
    GenValSet expanded_set;
    std::vector<BeamNode> pool;
    std::vector<std::vector<LayerItem>> layers;
    static constexpr int HARD_MAX_COST = 22;

    explicit MiniBeam(const Puzzle& p) : puzzle(p), vl(p.value_limit) {
        std::memset(is_dict_reg, 0, sizeof(is_dict_reg));
        expanded_set.init(16384);
        layers.resize(HARD_MAX_COST + 1);
    }

    bool build_base_dict(int target_K, i64 max_d, bool small_bias,
                         const std::vector<i64>& uncovered_sorted) {
        const int R = puzzle.registers;
        const int n_sv = static_cast<int>(puzzle.starting_values.size());
        if (R < 4) return false;

        dict_map.init(64);
        dvals.clear();
        dregs.clear();
        init_ops.clear();
        std::memset(is_dict_reg, 0, sizeof(is_dict_reg));

        bool reg_taken[64];
        std::memset(reg_taken, 0, sizeof(reg_taken));

        // Preserve unique starting_values in their original slots 0..n_sv-1.
        for (int idx = 0; idx < n_sv; ++idx) {
            i64 v = puzzle.starting_values[idx];
            if (dict_map.insert_if_absent(v, static_cast<uint8_t>(idx))) {
                dvals.push_back(v);
                dregs.push_back(static_cast<uint8_t>(idx));
                reg_taken[idx] = true;
                is_dict_reg[idx] = true;
            }
        }

        // Collect free registers: n_sv..R-1 first, then duplicate starting_values slots.
        std::vector<uint8_t> free_regs;
        for (int r = n_sv; r < R; ++r) {
            if (!reg_taken[r]) free_regs.push_back(static_cast<uint8_t>(r));
        }
        for (int r = 0; r < n_sv; ++r) {
            if (!reg_taken[r]) free_regs.push_back(static_cast<uint8_t>(r));
        }

        const bool has_one = (dict_map.find(1) != nullptr);
        const size_t need_free = has_one ? 2 : 3;
        if (free_regs.size() < need_free) return false;

        // Reserve 2 scratch registers s0, s1 from top of free_regs (46, 47 when R=48).
        s1 = free_regs.back();
        free_regs.pop_back();
        s0 = free_regs.back();
        free_regs.pop_back();

        size_t free_ptr = 0;
        if (has_one) {
            one_reg = *dict_map.find(1);
        } else {
            one_reg = free_regs[free_ptr++];
            init_ops.push_back({OP_DIV, 0, 0, one_reg});
            dict_map.insert_if_absent(1, one_reg);
            dvals.push_back(1);
            dregs.push_back(one_reg);
            is_dict_reg[one_reg] = true;
        }

        // Keep at least 1 pool register when possible.
        int max_possible_K = static_cast<int>(dvals.size() + (free_regs.size() - free_ptr));
        if (max_possible_K > static_cast<int>(dvals.size()) && free_regs.size() - free_ptr >= 2) {
            max_possible_K -= 1;
        }
        int eff_K = std::min(target_K, max_possible_K);
        int n_add = std::max(0, eff_K - static_cast<int>(dvals.size()));

        auto is_uncovered = [&](i64 v) -> bool {
            auto it = std::lower_bound(uncovered_sorted.begin(), uncovered_sorted.end(), v);
            return it != uncovered_sorted.end() && *it == v;
        };

        // Optional small-constant bias: try to add missing small primes {2, 3, 5, 7} if 1-op reachable.
        if (small_bias && n_add > 0) {
            static constexpr i64 wanted_small[4] = {2, 3, 5, 7};
            for (i64 w : wanted_small) {
                if (n_add <= 0 || w > vl) break;
                if (dict_map.find(w) != nullptr) continue;
                bool found = false;
                Instr ins{0, 0, 0, 0};
                const size_t cur_n = dvals.size();
                for (size_t i = 0; i < cur_n && !found; ++i) {
                    for (size_t j = i; j < cur_n && !found; ++j) {
                        i64 a = dvals[i], b = dvals[j];
                        uint8_t ra = dregs[i], rb = dregs[j];
                        if (static_cast<i128>(a) + b == w) {
                            ins = {OP_ADD, ra, rb, 0};
                            found = true;
                        } else if (static_cast<i128>(a) * b == w) {
                            ins = {OP_MUL, ra, rb, 0};
                            found = true;
                        } else if (a > b && a - b == w) {
                            ins = {OP_SUB, ra, rb, 0};
                            found = true;
                        } else if (b > a && b - a == w) {
                            ins = {OP_SUB, rb, ra, 0};
                            found = true;
                        } else if (b >= 2 && a > b && (a % b) == 0 && a / b == w) {
                            ins = {OP_DIV, ra, rb, 0};
                            found = true;
                        } else if (a >= 2 && b > a && (b % a) == 0 && b / a == w) {
                            ins = {OP_DIV, rb, ra, 0};
                            found = true;
                        }
                    }
                }
                if (found) {
                    uint8_t dest = free_regs[free_ptr++];
                    ins.d = dest;
                    init_ops.push_back(ins);
                    dict_map.insert_if_absent(w, dest);
                    dvals.push_back(w);
                    dregs.push_back(dest);
                    is_dict_reg[dest] = true;
                    --n_add;
                }
            }
        }

        i64 L = std::min(vl, max_d);
        if (L >= 2 && n_add > 0) {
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
                        if ((val & 1LL) == 0) score += 0.10;
                        if ((val % 3) == 0) score += 0.03;
                        for (size_t k = 0; k < cur_n; ++k) {
                            i64 dk = dvals[k];
                            if (dk >= 16 && (val % dk == 0 || (val >= 16 && dk % val == 0))) {
                                score += 0.05;
                                break;
                            }
                        }
                    }
                    if (score < 0.45 && is_uncovered(val)) score -= 0.35;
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
                        if (s <= static_cast<i128>(vl)) consider(static_cast<i64>(s), OP_ADD, ra, rb);
                        i128 p = static_cast<i128>(a) * static_cast<i128>(b);
                        if (p <= static_cast<i128>(vl)) consider(static_cast<i64>(p), OP_MUL, ra, rb);
                        if (a > b) consider(a - b, OP_SUB, ra, rb);
                        else if (b > a) consider(b - a, OP_SUB, rb, ra);
                        if (b >= 2 && a >= b && (a % b) == 0) consider(a / b, OP_DIV, ra, rb);
                        else if (a >= 2 && b > a && (b % a) == 0) consider(b / a, OP_DIV, rb, ra);
                    }
                }

                if (!found_cand) break;
                uint8_t dest = free_regs[free_ptr++];
                best_ins.d = dest;
                init_ops.push_back(best_ins);
                dict_map.insert_if_absent(best_val, dest);
                dvals.push_back(best_val);
                dregs.push_back(dest);
                is_dict_reg[dest] = true;
            }
        }

        pool_regs.clear();
        while (free_ptr < free_regs.size()) {
            pool_regs.push_back(free_regs[free_ptr++]);
        }

        // Sort (dvals, dregs) ascending by value.
        std::vector<std::pair<i64, uint8_t>> dpairs(dvals.size());
        for (size_t i = 0; i < dvals.size(); ++i) dpairs[i] = {dvals[i], dregs[i]};
        std::sort(dpairs.begin(), dpairs.end());
        m_ge2_indices.clear();
        m_ge8_indices.clear();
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
            if (dvals[i] >= 8) m_ge8_indices.push_back(static_cast<uint8_t>(i));
        }

        build_r1_and_tables(uncovered_sorted.empty() ? vl : uncovered_sorted.back());
        memo.init(4096);
        memo_ops_pool.clear();
        memo_ops_pool.reserve(16384);
        return true;
    }

    void build_r1_and_tables(i64 max_target) {
        const size_t K = dvals.size();
        struct RawR1 {
            i64 val;
            R1Entry e;
        };
        std::vector<RawR1> raw;
        raw.reserve(K * K * 2);

        FlatValMap<uint8_t> seen;
        seen.init(K * K * 2 + 64);

        auto add_r1 = [&](i64 val, uint8_t op, uint8_t ra, uint8_t rb) {
            if (val < 1 || val > vl) return;
            if (dict_map.find(val) != nullptr) return;
            if (raw.size() >= 65500) return;
            if (seen.insert_if_absent(val, 1)) {
                raw.push_back({val, {op, ra, rb}});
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
                if (b > a) add_r1(b - a, OP_SUB, rb, ra);
                if (a >= 2 && b > a && (b % a) == 0) add_r1(b / a, OP_DIV, rb, ra);
            }
        }

        // Sort R1 ascending by value for fast early-exit R1 op R1 and divisor checks.
        std::sort(raw.begin(), raw.end(), [](const RawR1& x, const RawR1& y) { return x.val < y.val; });

        r1_vals.resize(raw.size());
        r1_entries.resize(raw.size());
        r1_map.init(raw.size() * 2 + 64);
        r1_max = raw.empty() ? 0 : raw.back().val;
        for (size_t i = 0; i < raw.size(); ++i) {
            r1_vals[i] = raw[i].val;
            r1_entries[i] = raw[i].e;
            r1_map.insert_if_absent(raw[i].val, static_cast<uint16_t>(i));
        }

        two_plus.build(dvals, false);
        two_minus.build(dvals, true);

        const i64 m_three_min = (K >= 24) ? 16 : 8;
        const size_t est = std::max<size_t>(512, m_ge8_indices.size() * r1_vals.size());
        const size_t init_cap = std::min<size_t>(est * 2, 131072);
        three_plus.init(init_cap);
        three_minus.init(init_cap);

        const i64 max_plus_v = std::max<i64>(max_target, 10000000LL);
        for (uint8_t mi : m_ge8_indices) {
            const i64 m = dvals[mi];
            if (m < m_three_min) continue;
            for (size_t vi = 0; vi < r1_vals.size(); ++vi) {
                const i64 v = r1_vals[vi];
                const i64 rem = v % m;
                const uint16_t r1_idx = static_cast<uint16_t>(vi);
                if (v < max_plus_v) three_plus.insert_plus(mi, rem, r1_idx, v, r1_vals);
                const i64 neg_rem = (rem == 0) ? 0 : (m - rem);
                three_minus.insert_minus(mi, neg_rem, r1_idx, v, r1_vals);
            }
        }
    }

    inline void emit_r1(uint16_t r1_idx, uint8_t dest, std::vector<Instr>& out) const {
        const R1Entry& e = r1_entries[r1_idx];
        out.push_back({e.op, e.ra, e.rb, dest});
    }

    // Emit R2 into `dest` using `s1` as temp (when dest == s1, leaves s0 completely untouched!).
    inline void emit_r2(const R2Hit& hit, uint8_t dest, std::vector<Instr>& out) const {
        emit_r1(hit.r1_idx, s1, out);
        uint8_t a = (hit.src_a == REG_S1_SENTINEL) ? s1 : hit.src_a;
        uint8_t b = (hit.src_b == REG_S1_SENTINEL) ? s1 : hit.src_b;
        out.push_back({hit.op2, a, b, dest});
    }

    inline void emit_r1_op_r1(const R1OpR1Hit& hit, uint8_t dest, std::vector<Instr>& out) const {
        emit_r1(hit.idx_a, s0, out);
        emit_r1(hit.idx_b, s1, out);
        out.push_back({hit.op, s0, s1, dest});
    }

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

        if ((x & 1LL) == 0 && x >= 2 && (x >> 1) <= r1_max) {
            if (const uint16_t* p = r1_map.find(x >> 1)) {
                return {true, *p, OP_ADD, REG_S1_SENTINEL, REG_S1_SENTINEL};
            }
        }
        if (x >= 4 && x128 <= max_sq_reach) {
            i64 r = exact_isqrt(x);
            if (r <= r1_max && static_cast<i128>(r) * r == x128) {
                if (const uint16_t* p = r1_map.find(r)) {
                    return {true, *p, OP_MUL, REG_S1_SENTINEL, REG_S1_SENTINEL};
                }
            }
        }

        const size_t K = dvals.size();
        const bool can_add_sub_div = (x128 <= r1m128 + static_cast<i128>(d_max)) || (x < d_max);

        for (size_t i = 0; i < K; ++i) {
            const i64 c = dvals[i];
            const uint8_t rc = dregs[i];
            if (can_add_sub_div) {
                if (x > c && (x - c) <= r1_max) {
                    if (const uint16_t* p = r1_map.find(x - c)) {
                        return {true, *p, OP_ADD, REG_S1_SENTINEL, rc};
                    }
                }
                if (x128 + c <= r1m128 && x128 + c <= vl128) {
                    if (const uint16_t* p = r1_map.find(x + c)) {
                        return {true, *p, OP_SUB, REG_S1_SENTINEL, rc};
                    }
                }
                if (c > x && (c - x) <= r1_max) {
                    if (const uint16_t* p = r1_map.find(c - x)) {
                        return {true, *p, OP_SUB, rc, REG_S1_SENTINEL};
                    }
                }
                if (c >= 2) {
                    i128 xc = x128 * static_cast<i128>(c);
                    if (xc <= r1m128 && xc <= vl128) {
                        if (const uint16_t* p = r1_map.find(static_cast<i64>(xc))) {
                            return {true, *p, OP_DIV, REG_S1_SENTINEL, rc};
                        }
                    }
                }
                if (c > x && (c % x) == 0) {
                    i64 v = c / x;
                    if (v <= r1_max) {
                        if (const uint16_t* p = r1_map.find(v)) {
                            return {true, *p, OP_DIV, rc, REG_S1_SENTINEL};
                        }
                    }
                }
            }
            if (c >= 2 && x >= c && x128 <= r1m128 * static_cast<i128>(c)) {
                i64 q, rem;
                dfast[i].divmod(x, q, rem);
                if (rem == 0 && q <= r1_max) {
                    if (const uint16_t* p = r1_map.find(q)) {
                        return {true, *p, OP_MUL, REG_S1_SENTINEL, rc};
                    }
                }
            }
        }
        return hit;
    }

    // Exact 3-op check: x = u op v for u, v in R1.
    R1OpR1Hit check_r1_op_r1(i64 x) const {
        R1OpR1Hit hit;
        if (r1_vals.empty() || x < 1 || x > vl) return hit;
        const i128 x128 = static_cast<i128>(x);
        const i128 r1m128 = static_cast<i128>(r1_max);
        const i128 vl128 = static_cast<i128>(vl);

        // 1. x = u * v (u <= v in R1)
        if (x128 <= r1m128 * r1m128) {
            i64 min_u = static_cast<i64>((x128 + r1m128 - 1) / r1m128);
            auto it = std::lower_bound(r1_vals.begin(), r1_vals.end(), min_u);
            for (size_t idx = static_cast<size_t>(it - r1_vals.begin()); idx < r1_vals.size(); ++idx) {
                i64 u = r1_vals[idx];
                if (static_cast<i128>(u) * u > x128) break;
                if (u >= 2 && (x % u) == 0) {
                    i64 v = x / u;
                    if (v <= r1_max) {
                        if (const uint16_t* vp = r1_map.find(v)) {
                            return {true, static_cast<uint16_t>(idx), *vp, OP_MUL};
                        }
                    }
                }
            }
        }

        // 2. x = u + v (u <= v in R1)
        if (x128 <= r1m128 * 2) {
            i64 min_u = (x > r1_max) ? (x - r1_max) : 1;
            auto it = std::lower_bound(r1_vals.begin(), r1_vals.end(), min_u);
            for (size_t idx = static_cast<size_t>(it - r1_vals.begin()); idx < r1_vals.size(); ++idx) {
                i64 u = r1_vals[idx];
                if (static_cast<i128>(u) * 2 > x128) break;
                i64 v = x - u;
                if (v <= r1_max) {
                    if (const uint16_t* vp = r1_map.find(v)) {
                        return {true, static_cast<uint16_t>(idx), *vp, OP_ADD};
                    }
                }
            }
        }

        // 3. x = v - u (v = x + u <= min(vl, r1_max))
        if (x < r1_max) {
            const i64 lim = std::min(vl, r1_max) - x;
            for (size_t idx = 0; idx < r1_vals.size(); ++idx) {
                i64 u = r1_vals[idx];
                if (u > lim) break;
                if (const uint16_t* vp = r1_map.find(x + u)) {
                    return {true, *vp, static_cast<uint16_t>(idx), OP_SUB};
                }
            }
        }

        // 4. x = v / u (v = x * u <= min(vl, r1_max), u >= 2)
        if (x < r1_max) {
            const i128 lim = std::min(vl128, r1m128);
            for (size_t idx = 0; idx < r1_vals.size(); ++idx) {
                i64 u = r1_vals[idx];
                if (u < 2) continue;
                i128 v128 = x128 * static_cast<i128>(u);
                if (v128 > lim) break;
                if (const uint16_t* vp = r1_map.find(static_cast<i64>(v128))) {
                    return {true, *vp, static_cast<uint16_t>(idx), OP_DIV};
                }
            }
        }

        return hit;
    }

    // Build `val >= 2` into `s0` via binary double-and-add (guaranteed valid fallback).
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

    // Backward beam search synthesizing `val` into `s0` within `budget` ops (inclusive).
    bool beam_search_s0(i64 val, int budget, int eff_beam_w, std::vector<Instr>& out_ops) {
        out_ops.clear();
        if (budget < 1 || val < 1 || val > vl) return false;
        const int eff_max_cost = std::min(budget, HARD_MAX_COST);

        int best_total = eff_max_cost + 1;
        int32_t best_node = -1;
        TermKind best_term = TERM_NONE;
        uint8_t best_term_dreg = 0;
        uint16_t best_term_r1 = 0;
        R2Hit best_term_r2;
        R1OpR1Hit best_term_r1r1;

        expanded_set.clear();
        pool.clear();
        std::vector<i64> layer_cap(static_cast<size_t>(eff_max_cost) + 1,
                                   std::numeric_limits<i64>::max());
        for (int g = 0; g <= eff_max_cost; ++g) layers[g].clear();

        pool.push_back({val, -1, 0, 0, STEP_NONE});
        layers[0].push_back({val, 0});

        const i128 vl128 = static_cast<i128>(vl);
        const size_t K = dvals.size();
        const size_t compact_thresh = static_cast<size_t>(eff_beam_w) * 3;

        auto compact_layer = [&](int lg) {
            auto& vec = layers[lg];
            std::sort(vec.begin(), vec.end(),
                      [](const LayerItem& a, const LayerItem& b) { return a.val < b.val; });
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
            if (write == static_cast<size_t>(eff_beam_w)) layer_cap[lg] = vec.back().val;
        };

        auto push_child = [&](int next_g, i64 q, int32_t parent_idx, uint16_t aux_idx,
                              uint8_t m_reg, StepKind kind) {
            if (next_g >= best_total || q < 1 || q > vl) return;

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
            if (layers[next_g].size() >= compact_thresh) compact_layer(next_g);
        };

        for (int g = 0; g < eff_max_cost; ++g) {
            if (g + 1 >= best_total) break;
            auto& cur = layers[g];
            if (cur.empty()) continue;

            if (g > 0) {
                std::sort(cur.begin(), cur.end(),
                          [](const LayerItem& a, const LayerItem& b) { return a.val < b.val; });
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
            if (g > 0 && g + 3 < best_total) {
                const size_t check_lim = std::min<size_t>(cur.size(), 32);
                for (size_t idx = 0; idx < check_lim; ++idx) {
                    if (g + 3 >= best_total) break;
                    R1OpR1Hit h = check_r1_op_r1(cur[idx].val);
                    if (h.found) {
                        best_total = g + 3;
                        best_node = cur[idx].nid;
                        best_term = TERM_R1_OP_R1;
                        best_term_r1r1 = h;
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
                const i64 cap2 = (g2 <= eff_max_cost) ? std::max(layer_cap[g2], r1_max + 1) : 0;
                const i64 cap3 = (g3 <= eff_max_cost) ? std::max(layer_cap[g3], r1_max + 1) : 0;

                for (int idx_m = static_cast<int>(m_ge2_indices.size()) - 1; idx_m >= 0; --idx_m) {
                    const uint8_t mi = m_ge2_indices[static_cast<size_t>(idx_m)];
                    const i64 m = dvals[mi];
                    const uint8_t mreg = dregs[mi];
                    i64 q_exact, rem;
                    dfast[mi].divmod(x, q_exact, rem);

                    if (rem == 0 && q_exact >= 1 && g1 < best_total) {
                        push_child(g1, q_exact, nid, 0, mreg, STEP_DIV_M);
                    }

                    if (do_g2 && g2 < best_total) {
                        const bool can_2p =
                            (x > m) && (x <= d_max || (q_exact - (d_max / m) - 1) < cap2);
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

                    if (do_g3 && m >= ((K >= 24) ? 16 : 8) && g3 < best_total) {
                        const bool can_3p =
                            (x > m) && (x <= r1_max || (q_exact - (r1_max / m) - 1) < cap3);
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
                            if (x > r) push_child(g1, x - r, nid, rreg, 0, STEP_SUB_R);
                            else if (r > x && (r - x) < x) push_child(g1, r - x, nid, rreg, 0, STEP_RSUB);
                            if (static_cast<i128>(x) + static_cast<i128>(r) <= vl128) {
                                push_child(g1, x + r, nid, rreg, 0, STEP_ADD_R);
                            }
                        }
                    }
                }
            }
        }

        if (best_node < 0 || best_total > eff_max_cost) return false;

        std::vector<int32_t> path;
        for (int32_t cur = best_node; cur != -1; cur = pool[cur].parent) path.push_back(cur);

        out_ops.clear();
        out_ops.reserve(static_cast<size_t>(best_total));
        uint8_t src_reg = s0;

        if (best_term == TERM_DICT) {
            src_reg = best_term_dreg;
        } else if (best_term == TERM_R1) {
            emit_r1(best_term_r1, s0, out_ops);
            src_reg = s0;
        } else if (best_term == TERM_R2) {
            emit_r2(best_term_r2, s0, out_ops);
            src_reg = s0;
        } else if (best_term == TERM_R1_OP_R1) {
            emit_r1_op_r1(best_term_r1r1, s0, out_ops);
            src_reg = s0;
        } else {
            return false;
        }

        for (size_t p = 0; p + 1 < path.size(); ++p) {
            const BeamNode& node = pool[path[p]];
            switch (static_cast<StepKind>(node.kind)) {
                case STEP_DIV_M:
                    out_ops.push_back({OP_MUL, src_reg, node.m_reg, s0});
                    break;
                case STEP_SQRT:
                    out_ops.push_back({OP_MUL, src_reg, src_reg, s0});
                    break;
                case STEP_HALF:
                    out_ops.push_back({OP_ADD, src_reg, src_reg, s0});
                    break;
                case STEP_SUB_R:
                    out_ops.push_back({OP_ADD, src_reg, static_cast<uint8_t>(node.aux_idx), s0});
                    break;
                case STEP_ADD_R:
                    out_ops.push_back({OP_SUB, src_reg, static_cast<uint8_t>(node.aux_idx), s0});
                    break;
                case STEP_RSUB:
                    out_ops.push_back({OP_SUB, static_cast<uint8_t>(node.aux_idx), src_reg, s0});
                    break;
                case STEP_2OP_PLUS:
                    out_ops.push_back({OP_MUL, src_reg, node.m_reg, s0});
                    out_ops.push_back({OP_ADD, s0, static_cast<uint8_t>(node.aux_idx), s0});
                    break;
                case STEP_2OP_MINUS:
                    out_ops.push_back({OP_MUL, src_reg, node.m_reg, s0});
                    out_ops.push_back({OP_SUB, s0, static_cast<uint8_t>(node.aux_idx), s0});
                    break;
                case STEP_3OP_PLUS:
                    emit_r1(node.aux_idx, s1, out_ops);
                    out_ops.push_back({OP_MUL, src_reg, node.m_reg, s0});
                    out_ops.push_back({OP_ADD, s0, s1, s0});
                    break;
                case STEP_3OP_MINUS:
                    emit_r1(node.aux_idx, s1, out_ops);
                    out_ops.push_back({OP_MUL, src_reg, node.m_reg, s0});
                    out_ops.push_back({OP_SUB, s0, s1, s0});
                    break;
                default:
                    out_ops.clear();
                    return false;
            }
            src_reg = s0;
        }
        return true;
    }

    // Smooth trial division up to 1000 into s0 (uses only s0, s1).
    bool try_smooth_s0(i64 x, int max_budget, std::vector<Instr>& best_ops, int rec_depth = 0) {
        if (max_budget < 2 || x < 4 || x > vl || rec_depth > 3) return false;

        // Trial divide by primes <= 1000.
        i64 rem = x;
        std::vector<std::pair<int, int>> pf;
        for (int idx = 0; idx < NUM_PRIMES_1000; ++idx) {
            int p = PRIMES_1000[idx];
            if (static_cast<i128>(p) * p > static_cast<i128>(rem)) break;
            if ((rem % p) == 0) {
                int e = 0;
                while ((rem % p) == 0) {
                    rem /= p;
                    ++e;
                }
                pf.push_back({p, e});
            }
        }
        if (rem > 1 && rem <= 1000) {
            pf.push_back({static_cast<int>(rem), 1});
            rem = 1;
        }
        if (pf.empty()) return false;

        struct MulChunk {
            uint8_t kind;  // 0 = dict, 1 = r1, 2 = r2
            uint8_t dreg;
            uint16_t r1_idx;
            R2Hit r2;
            i64 val;
        };

        auto decompose_chunks = [&](i64 num, std::vector<MulChunk>& chunks, i64& leftover) {
            chunks.clear();
            i64 cur = num;
            while (cur > 1) {
                // Stop if cur itself is trivially buildable as seed.
                if (cur <= d_max && dict_map.find(cur) != nullptr) break;
                if (cur <= r1_max && r1_map.find(cur) != nullptr) break;

                // Pick best divisor in B or R1 maximizing log(v) / (1 + cost).
                double best_ratio = -1.0;
                MulChunk best_c{};
                bool found = false;

                for (uint8_t mi : m_ge2_indices) {
                    i64 d = dvals[mi];
                    if (d > cur) break;
                    if ((cur % d) == 0) {
                        double r = std::log(static_cast<double>(d));
                        if (r > best_ratio) {
                            best_ratio = r;
                            best_c = {0, dregs[mi], 0, {}, d};
                            found = true;
                        }
                    }
                }
                for (size_t ri = 0; ri < r1_vals.size(); ++ri) {
                    i64 v = r1_vals[ri];
                    if (v < 2) continue;
                    if (v > cur) break;
                    if ((cur % v) == 0) {
                        double r = std::log(static_cast<double>(v)) * 0.5;
                        if (r > best_ratio) {
                            best_ratio = r;
                            best_c = {1, 0, static_cast<uint16_t>(ri), {}, v};
                            found = true;
                        }
                    }
                }
                if (found) {
                    chunks.push_back(best_c);
                    cur /= best_c.val;
                    continue;
                }

                // Fallback: try prime factors / small pairs in R2.
                bool found_r2 = false;
                for (const auto& pe : pf) {
                    int p = pe.first;
                    if ((cur % p) != 0) continue;
                    // Try p^2 first if it divides cur
                    if (cur % (static_cast<i64>(p) * p) == 0) {
                        R2Hit h2 = check_r2(static_cast<i64>(p) * p);
                        if (h2.found) {
                            chunks.push_back({2, 0, 0, h2, static_cast<i64>(p) * p});
                            cur /= (static_cast<i64>(p) * p);
                            found_r2 = true;
                            break;
                        }
                    }
                    R2Hit h1 = check_r2(p);
                    if (h1.found) {
                        chunks.push_back({2, 0, 0, h1, p});
                        cur /= p;
                        found_r2 = true;
                        break;
                    }
                }
                if (!found_r2) break;
            }
            leftover = cur;
        };

        auto emit_chunk_mul = [&](const MulChunk& c, uint8_t& src_reg, std::vector<Instr>& ops) {
            if (c.kind == 0) {
                ops.push_back({OP_MUL, src_reg, c.dreg, s0});
            } else if (c.kind == 1) {
                emit_r1(c.r1_idx, s1, ops);
                ops.push_back({OP_MUL, src_reg, s1, s0});
            } else {
                emit_r2(c.r2, s1, ops);
                ops.push_back({OP_MUL, src_reg, s1, s0});
            }
            src_reg = s0;
        };

        bool any = false;
        int best_len = max_budget + 1;

        // Strategy S1: Square-first (x = sq^2 * odd) when sq >= 2.
        i64 sq = 1;
        for (const auto& pe : pf) {
            for (int k = 0; k < pe.second / 2; ++k) sq *= pe.first;
        }
        if (sq >= 2 && static_cast<i128>(sq) * sq <= static_cast<i128>(vl)) {
            i64 odd = x / (sq * sq);
            std::vector<MulChunk> odd_chunks;
            i64 odd_rem = 1;
            if (odd > 1) {
                decompose_chunks(odd, odd_chunks, odd_rem);
                if (odd_rem > 1) {
                    if (const uint8_t* dr = dict_map.find(odd_rem)) {
                        odd_chunks.push_back({0, *dr, 0, {}, odd_rem});
                        odd_rem = 1;
                    } else if (const uint16_t* r1p = r1_map.find(odd_rem)) {
                        odd_chunks.push_back({1, 0, *r1p, {}, odd_rem});
                        odd_rem = 1;
                    } else {
                        R2Hit h = check_r2(odd_rem);
                        if (h.found) {
                            odd_chunks.push_back({2, 0, 0, h, odd_rem});
                            odd_rem = 1;
                        }
                    }
                }
            }
            if (odd_rem == 1) {
                int chunk_ops = 0;
                for (const auto& c : odd_chunks) chunk_ops += (c.kind + 1);
                int sq_budget = best_len - 1 - chunk_ops - 1;
                if (sq_budget >= 0) {
                    const MemoEntry& sq_m = query(sq, sq_budget, 100, true, rec_depth + 1);
                    if (sq_m.found && sq_m.cost + 1 + chunk_ops < best_len) {
                        std::vector<Instr> cand;
                        uint8_t src_reg = s0;
                        if (sq_m.cost == 0) {
                            src_reg = sq_m.dict_reg;
                        } else {
                            cand.insert(cand.end(), memo_ops_pool.begin() + sq_m.ops_offset,
                                        memo_ops_pool.begin() + sq_m.ops_offset + sq_m.ops_len);
                            src_reg = s0;
                        }
                        cand.push_back({OP_MUL, src_reg, src_reg, s0});
                        src_reg = s0;
                        for (const auto& c : odd_chunks) emit_chunk_mul(c, src_reg, cand);
                        if (static_cast<int>(cand.size()) < best_len) {
                            best_len = static_cast<int>(cand.size());
                            best_ops = std::move(cand);
                            any = true;
                        }
                    }
                }
            }
        }

        // Strategy S2: Greedy B/R1/R2 multiplicative chunking.
        {
            std::vector<MulChunk> chunks;
            i64 seed = x;
            decompose_chunks(x, chunks, seed);
            if (!chunks.empty() && seed < x) {
                if (seed == 1) {
                    // Use the most expensive chunk to initialize s0 directly (saves 1 multiply).
                    size_t init_i = 0;
                    for (size_t i = 1; i < chunks.size(); ++i) {
                        if (chunks[i].kind > chunks[init_i].kind) init_i = i;
                    }
                    std::vector<Instr> cand;
                    uint8_t src_reg = s0;
                    if (chunks[init_i].kind == 0) {
                        src_reg = chunks[init_i].dreg;
                    } else if (chunks[init_i].kind == 1) {
                        emit_r1(chunks[init_i].r1_idx, s0, cand);
                        src_reg = s0;
                    } else {
                        emit_r2(chunks[init_i].r2, s0, cand);
                        src_reg = s0;
                    }
                    for (size_t i = 0; i < chunks.size(); ++i) {
                        if (i == init_i) continue;
                        emit_chunk_mul(chunks[i], src_reg, cand);
                    }
                    if (!cand.empty() && static_cast<int>(cand.size()) < best_len) {
                        best_len = static_cast<int>(cand.size());
                        best_ops = std::move(cand);
                        any = true;
                    }
                } else {
                    int chunk_ops = 0;
                    for (const auto& c : chunks) chunk_ops += (c.kind + 1);
                    int seed_budget = best_len - chunk_ops - 1;
                    if (seed_budget >= 0) {
                        const MemoEntry& sm = query(seed, seed_budget, 100, false, rec_depth + 1);
                        if (sm.found && sm.cost + chunk_ops < best_len) {
                            std::vector<Instr> cand;
                            uint8_t src_reg = s0;
                            if (sm.cost == 0) {
                                src_reg = sm.dict_reg;
                            } else {
                                cand.insert(cand.end(), memo_ops_pool.begin() + sm.ops_offset,
                                            memo_ops_pool.begin() + sm.ops_offset + sm.ops_len);
                                src_reg = s0;
                            }
                            for (const auto& c : chunks) emit_chunk_mul(c, src_reg, cand);
                            if (!cand.empty() && static_cast<int>(cand.size()) < best_len) {
                                best_len = static_cast<int>(cand.size());
                                best_ops = std::move(cand);
                                any = true;
                            }
                        }
                    }
                }
            }
        }

        return any;
    }

    // Fast O(1)/microsecond exact check for cost <= 2 (B, R1, R2 only; zero beam search).
    int fast_cost_le2(i64 x) const {
        if (x < 1 || x > vl) return INF_COST;
        if (const MemoEntry* me = memo.find(x)) {
            if (me->found) return static_cast<int>(me->cost);
            if (me->max_budget_tried >= 2) return INF_COST;
        }
        if (x <= d_max && dict_map.find(x) != nullptr) return 0;
        if (x <= r1_max && r1_map.find(x) != nullptr) return 1;
        if (check_r2(x).found) return 2;
        return INF_COST;
    }

    // Fast exact check for cost <= 3 (B, R1, R2, R1 op R1; zero beam search).
    int fast_cost_le3(i64 x) const {
        int c2 = fast_cost_le2(x);
        if (c2 <= 2) return c2;
        if (const MemoEntry* me = memo.find(x)) {
            if (me->found) return static_cast<int>(me->cost);
            if (me->max_budget_tried >= 3) return INF_COST;
        }
        if (check_r1_op_r1(x).found) return 3;
        return INF_COST;
    }

    // Unified memoized query: finds ops synthesizing `x` into `s0` within `budget`.
    const MemoEntry& query(i64 x, int budget, int bw = 120, bool try_smooth = true, int rec_depth = 0) {
        static const MemoEntry kMiss{};
        if (x < 1 || x > vl || budget < 0) return kMiss;
        const int eff_budget = std::min(budget, HARD_MAX_COST);

        if (const MemoEntry* existing = memo.find(x)) {
            if (existing->found && existing->cost <= eff_budget) return *existing;
            if (!existing->found && existing->max_budget_tried >= eff_budget) return *existing;
            if (existing->found && existing->max_budget_tried >= eff_budget) return *existing;
        }

        // Exact cost 0: B
        if (x <= d_max) {
            if (const uint8_t* dr = dict_map.find(x)) {
                MemoEntry e;
                e.cost = 0;
                e.dict_reg = *dr;
                e.max_budget_tried = HARD_MAX_COST;
                e.found = true;
                return memo.insert_or_assign(x, e);
            }
        }
        if (eff_budget == 0) return kMiss;

        // Exact cost 1: R1
        if (x <= r1_max) {
            if (const uint16_t* r1p = r1_map.find(x)) {
                uint32_t off = static_cast<uint32_t>(memo_ops_pool.size());
                emit_r1(*r1p, s0, memo_ops_pool);
                MemoEntry e;
                e.ops_offset = off;
                e.ops_len = 1;
                e.cost = 1;
                e.max_budget_tried = HARD_MAX_COST;
                e.found = true;
                return memo.insert_or_assign(x, e);
            }
        }
        if (eff_budget == 1) {
            MemoEntry e;
            if (const MemoEntry* old = memo.find(x)) e = *old;
            if (e.max_budget_tried < 1) e.max_budget_tried = 1;
            return memo.insert_or_assign(x, e);
        }

        // Exact cost 2: R2
        R2Hit r2 = check_r2(x);
        if (r2.found) {
            uint32_t off = static_cast<uint32_t>(memo_ops_pool.size());
            emit_r2(r2, s0, memo_ops_pool);
            MemoEntry e;
            e.ops_offset = off;
            e.ops_len = 2;
            e.cost = 2;
            e.max_budget_tried = HARD_MAX_COST;
            e.found = true;
            return memo.insert_or_assign(x, e);
        }
        if (eff_budget == 2) {
            MemoEntry e;
            if (const MemoEntry* old = memo.find(x)) e = *old;
            if (e.max_budget_tried < 2) e.max_budget_tried = 2;
            return memo.insert_or_assign(x, e);
        }

        // Exact cost 3: R1 op R1
        R1OpR1Hit r1r1 = check_r1_op_r1(x);
        if (r1r1.found) {
            uint32_t off = static_cast<uint32_t>(memo_ops_pool.size());
            emit_r1_op_r1(r1r1, s0, memo_ops_pool);
            MemoEntry e;
            e.ops_offset = off;
            e.ops_len = 3;
            e.cost = 3;
            e.max_budget_tried = HARD_MAX_COST;
            e.found = true;
            return memo.insert_or_assign(x, e);
        }
        if (eff_budget == 3) {
            MemoEntry e;
            if (const MemoEntry* old = memo.find(x)) e = *old;
            if (e.max_budget_tried < 3) e.max_budget_tried = 3;
            return memo.insert_or_assign(x, e);
        }

        // Cost >= 4: Backward beam search + optional smooth trial division.
        std::vector<Instr> best_ops;
        bool found = beam_search_s0(x, eff_budget, bw, best_ops);
        int cur_best = found ? static_cast<int>(best_ops.size()) : (eff_budget + 1);

        if (try_smooth && cur_best > 4) {
            std::vector<Instr> smooth_ops;
            if (try_smooth_s0(x, cur_best - 1, smooth_ops, rec_depth)) {
                if (static_cast<int>(smooth_ops.size()) < cur_best) {
                    best_ops = std::move(smooth_ops);
                    cur_best = static_cast<int>(best_ops.size());
                    found = true;
                }
            }
        }

        MemoEntry e;
        if (const MemoEntry* old = memo.find(x)) e = *old;
        if (found && (!e.found || static_cast<int>(best_ops.size()) < e.cost)) {
            uint32_t off = static_cast<uint32_t>(memo_ops_pool.size());
            memo_ops_pool.insert(memo_ops_pool.end(), best_ops.begin(), best_ops.end());
            e.ops_offset = off;
            e.ops_len = static_cast<uint16_t>(best_ops.size());
            e.cost = static_cast<uint16_t>(best_ops.size());
            e.found = true;
        }
        if (eff_budget > e.max_budget_tried) {
            e.max_budget_tried = static_cast<uint8_t>(eff_budget);
        }
        return memo.insert_or_assign(x, e);
    }

    // Emit ops to materialize `x` (into `s0` or returning its `B` dict_reg). Guaranteed valid.
    void emit_value(i64 x, uint8_t& out_reg, std::vector<Instr>& out, int bw = 160) {
        const MemoEntry& e = query(x, 20, bw, true, 0);
        if (e.found) {
            if (e.cost == 0) {
                out_reg = e.dict_reg;
                return;
            }
            out.insert(out.end(), memo_ops_pool.begin() + e.ops_offset,
                       memo_ops_pool.begin() + e.ops_offset + e.ops_len);
            out_reg = s0;
            return;
        }
        std::vector<Instr> bin;
        build_binary_into_s0(x, bin);
        out.insert(out.end(), bin.begin(), bin.end());
        out_reg = s0;
    }

    // Exact cost to materialize `x` (with guaranteed binary fallback upper bound).
    int cost_guaranteed(i64 x, int budget = 20, int bw = 160) {
        const MemoEntry& e = query(x, budget, bw, true, 0);
        if (e.found) return static_cast<int>(e.cost);
        // Binary fallback length
        if (x == 1) return 0;
        int msb = 63 - __builtin_clzll(static_cast<u64>(x));
        int popc = __builtin_popcountll(static_cast<u64>(x));
        return msb + popc - 1;
    }
};

// ---------- Relation Graph & Exact Edmonds' Chu-Liu Arborescence ----------

enum EdgeKind : uint8_t {
    EDGE_NONE = 0,
    EDGE_ROOT_DICT,    // already in B (0 ops)
    EDGE_ROOT_DIRECT,  // MiniBeam(target) -> dest
    EDGE_ROOT_SMOOTH,  // MiniBeam(v) -> dest; dest = dest +- delta
    EDGE_ROOT_FACTOR,  // a -> dest; b -> s0; dest = a * b; (+- delta)
    EDGE_ROOT_SQ,      // sr -> s0; dest = sr * sr (+- delta)
    EDGE_SELF_DOUBLE,  // dest = r_j + r_j (1 op)
    EDGE_SELF_SQUARE,  // dest = r_j * r_j (1 op)
    EDGE_ADD_DELTA,    // dest = r_j + delta
    EDGE_SUB_DELTA,    // dest = r_j - delta
    EDGE_MUL_OFFSET,   // dest = q * r_j (+- delta)
    EDGE_DIV_OFFSET,   // dest = (r_j / d) (+- delta)
    EDGE_RAT_MULDIV,   // Order A: dest = (r_j * p) / d (+- delta)
    EDGE_RAT_DIVMUL    // Order B: dest = (r_j / d) * p (+- delta)
};

struct EdgeSpec {
    int cost = INF_COST;
    EdgeKind kind = EDGE_NONE;
    i64 param1 = 0;  // v (smooth), a (factor), sr (sq), q (mul), p (rat)
    i64 param2 = 0;  // b (factor), d (div/rat)
    i64 delta = 0;   // |offset| >= 0
    bool sub_delta = false;
};

struct DirEdge {
    int u;
    int v;
    int w;
    int spec_idx;  // index into specs array
};

struct McaResult {
    bool valid = false;
    int total_cost = INF_COST;
    std::vector<int> parent;        // parent[v] for v in 0..n-1 (parent[0] = -1)
    std::vector<int> in_spec_idx;   // spec_idx of chosen incoming edge to v
};

// Exact Edmonds' Chu-Liu Minimum-Cost Arborescence rooted at `root = 0`.
static bool chu_liu_recursive(int n, int root, const std::vector<DirEdge>& edges,
                              std::vector<int>& out_edge_indices) {
    // Step 1: pick cheapest incoming edge for every v != root.
    std::vector<int> best_in(n, -1);
    std::vector<int> best_w(n, INF_COST);
    for (int idx = 0; idx < static_cast<int>(edges.size()); ++idx) {
        const DirEdge& e = edges[idx];
        if (e.v == root || e.u == e.v) continue;
        if (e.w < best_w[e.v]) {
            best_w[e.v] = e.w;
            best_in[e.v] = idx;
        }
    }
    for (int v = 0; v < n; ++v) {
        if (v != root && best_in[v] == -1) return false;
    }

    // Step 2: detect cycles.
    std::vector<int> vis(n, -1);
    std::vector<int> comp(n, -1);
    std::vector<uint8_t> in_cycle(n, 0);
    int num_comp = 0;
    bool has_cycle = false;

    for (int v = 0; v < n; ++v) {
        int cur = v;
        while (cur != root && vis[cur] == -1 && comp[cur] == -1) {
            vis[cur] = v;
            cur = edges[best_in[cur]].u;
        }
        if (cur != root && vis[cur] == v) {
            has_cycle = true;
            int x = cur;
            do {
                comp[x] = num_comp;
                in_cycle[x] = 1;
                x = edges[best_in[x]].u;
            } while (x != cur);
            ++num_comp;
        }
    }

    if (!has_cycle) {
        out_edge_indices.clear();
        for (int v = 0; v < n; ++v) {
            if (v != root) out_edge_indices.push_back(best_in[v]);
        }
        return true;
    }

    for (int v = 0; v < n; ++v) {
        if (comp[v] == -1) comp[v] = num_comp++;
    }

    // Step 3: contract cycles into supernodes.
    std::vector<DirEdge> sub_edges;
    sub_edges.reserve(edges.size());
    std::vector<int> sub_to_orig;
    sub_to_orig.reserve(edges.size());

    for (int idx = 0; idx < static_cast<int>(edges.size()); ++idx) {
        const DirEdge& e = edges[idx];
        int cu = comp[e.u];
        int cv = comp[e.v];
        if (cu == cv) continue;
        int nw = e.w - (in_cycle[e.v] ? best_w[e.v] : 0);
        sub_edges.push_back({cu, cv, nw, e.spec_idx});
        sub_to_orig.push_back(idx);
    }

    std::vector<int> sub_chosen;
    if (!chu_liu_recursive(num_comp, comp[root], sub_edges, sub_chosen)) return false;

    // Step 4: expand contracted solution back to current graph.
    std::vector<int> final_in = best_in;
    for (int sub_idx : sub_chosen) {
        int orig_idx = sub_to_orig[sub_idx];
        int orig_v = edges[orig_idx].v;
        final_in[orig_v] = orig_idx;
    }

    out_edge_indices.clear();
    for (int v = 0; v < n; ++v) {
        if (v != root) out_edge_indices.push_back(final_in[v]);
    }
    return true;
}

static McaResult solve_mca(int n, const std::vector<DirEdge>& edges) {
    McaResult res;
    std::vector<int> chosen;
    if (!chu_liu_recursive(n, 0, edges, chosen)) return res;

    res.parent.assign(n, -1);
    res.in_spec_idx.assign(n, -1);
    int total = 0;
    for (int idx : chosen) {
        const DirEdge& e = edges[idx];
        res.parent[e.v] = e.u;
        res.in_spec_idx[e.v] = e.spec_idx;
        total += e.w;
    }
    // Sanity check: verify no cycle and every node reaches 0.
    for (int v = 1; v < n; ++v) {
        int cur = v;
        int steps = 0;
        while (cur != 0 && cur != -1 && steps <= n) {
            cur = res.parent[cur];
            ++steps;
        }
        if (cur != 0) return McaResult{};
    }
    res.valid = true;
    res.total_cost = total;
    return res;
}

// ---------- Root & Pairwise Relation Discovery ----------

// Compute best ROOT -> x edge (MiniBeam + exact square + segmented 1000-smooth sieve +-256 + factor pair).
static EdgeSpec find_best_root_edge(MiniBeam& mb, i64 x, int bw = 200) {
    EdgeSpec best;
    const i64 vl = mb.vl;

    if (const uint8_t* dr = mb.dict_map.find(x)) {
        (void)dr;
        best.cost = 0;
        best.kind = EDGE_ROOT_DICT;
        return best;
    }

    // 1. Direct MiniBeam (includes R1, R2, R1opR1, backward beam, and smooth decomposition).
    int direct_cost = mb.cost_guaranteed(x, 20, bw);
    best.cost = direct_cost;
    best.kind = EDGE_ROOT_DIRECT;
    if (best.cost <= 2) return best;

    // 2. Near-square checks: sr^2 +- delta, (sr+1)^2 - delta, sr*(sr+1) +- delta
    if (x >= 16) {
        i64 sr = exact_isqrt(x);
        auto try_sq = [&](i64 base_r) {
            if (base_r < 2) return;
            i128 sq128 = static_cast<i128>(base_r) * base_r;
            if (sq128 > static_cast<i128>(vl)) return;
            i64 sq = static_cast<i64>(sq128);
            bool sub_d = (sq > x);
            i64 delta = sub_d ? (sq - x) : (x - sq);
            int d_cost = 0;
            if (delta > 0) {
                int db = best.cost - 3;
                if (db < 0) return;
                const MemoEntry& dm = mb.query(delta, std::min(db, 10), 100, true);
                if (!dm.found) return;
                d_cost = static_cast<int>(dm.cost) + 1;
            }
            int rb = best.cost - 1 - d_cost - 1;
            if (rb < 0) return;
            const MemoEntry& rm = mb.query(base_r, std::min(rb, 16), 140, true);
            if (!rm.found) return;
            int tot = static_cast<int>(rm.cost) + 1 + d_cost;
            if (tot < best.cost) {
                best = {tot, EDGE_ROOT_SQ, base_r, 0, delta, sub_d};
            }
        };
        try_sq(sr);
        try_sq(sr + 1);
    }

    // 3. Segmented 1000-smooth sieve on [max(1, x - 256), min(vl, x + 256)].
    if (x >= 16 && best.cost > 3) {
        const i64 lo = std::max<i64>(1, x - 256);
        const i64 hi = std::min<i64>(vl, x + 256);
        const int L = static_cast<int>(hi - lo + 1);
        i64 rem_arr[515];
        for (int k = 0; k < L; ++k) rem_arr[k] = lo + k;

        for (int pi = 0; pi < NUM_PRIMES_1000; ++pi) {
            const int p = PRIMES_1000[pi];
            if (p > hi) break;
            i64 r = lo % p;
            int idx = (r == 0) ? 0 : static_cast<int>(p - r);
            for (; idx < L; idx += p) {
                while ((rem_arr[idx] % p) == 0) rem_arr[idx] /= p;
            }
        }

        struct SmoothCand {
            i64 v;
            i64 rem;
            i64 smooth_part;
            i64 delta;
            bool sub_d;
            int c_cost_est;
        };
        std::vector<SmoothCand> full_smooth;
        std::vector<SmoothCand> part_smooth;

        for (int k = 0; k < L; ++k) {
            i64 v = lo + k;
            i64 r = rem_arr[k];
            i64 S = v / r;
            if (S == 1) continue;  // No smooth factor <= 1000
            bool sub_d = (v > x);
            i64 delta = sub_d ? (v - x) : (x - v);
            int c_est = (delta == 0) ? 0 : mb.fast_cost_le3(delta);
            if (delta > 0 && c_est >= INF_COST) c_est = 4;

            if (r == 1) {
                full_smooth.push_back({v, 1, S, delta, sub_d, c_est});
            } else if (S >= 16 && (r <= 10000000LL || S >= 1000)) {
                part_smooth.push_back({v, r, S, delta, sub_d, c_est});
            }
        }

        // Evaluate top 4 fully-smooth offsets.
        std::sort(full_smooth.begin(), full_smooth.end(),
                  [](const SmoothCand& a, const SmoothCand& b) {
                      if (a.c_cost_est != b.c_cost_est) return a.c_cost_est < b.c_cost_est;
                      return a.delta < b.delta;
                  });
        const size_t n_full = std::min<size_t>(full_smooth.size(), 4);
        for (size_t idx = 0; idx < n_full; ++idx) {
            const auto& sc = full_smooth[idx];
            int d_cost = 0;
            if (sc.delta > 0) {
                int db = best.cost - 3;
                if (db < 0) continue;
                const MemoEntry& dm = mb.query(sc.delta, std::min(db, 6), 64, false);
                if (!dm.found) continue;
                d_cost = static_cast<int>(dm.cost) + 1;
            }
            int vb = best.cost - d_cost - 1;
            if (vb < 1) continue;
            const MemoEntry& vm = mb.query(sc.v, std::min(vb, 16), 96, true);
            if (vm.found && static_cast<int>(vm.cost) + d_cost < best.cost) {
                best = {static_cast<int>(vm.cost) + d_cost, EDGE_ROOT_SMOOTH, sc.v, 0, sc.delta,
                        sc.sub_d};
            }
            // Also try balanced smooth factor pair v = a * b near sqrt(v) for top 2 candidates
            if (idx < 2 && sc.v >= 100) {
                i64 target_a = exact_isqrt(sc.v);
                i64 a = 1;
                i64 tmp = sc.v;
                for (int pi = NUM_PRIMES_1000 - 1; pi >= 0 && tmp > 1; --pi) {
                    int p = PRIMES_1000[pi];
                    while ((tmp % p) == 0) {
                        tmp /= p;
                        if (static_cast<i128>(a) * p <= static_cast<i128>(target_a) * 2) {
                            a *= p;
                        }
                    }
                }
                i64 b = sc.v / a;
                if (a >= 2 && b >= 2 && a < sc.v && b < sc.v) {
                    int fb = best.cost - d_cost - 2;
                    if (fb >= 0) {
                        const MemoEntry& am = mb.query(a, std::min(fb, 12), 80, true);
                        if (am.found) {
                            int bb = best.cost - d_cost - 1 - static_cast<int>(am.cost) - 1;
                            if (bb >= 0) {
                                const MemoEntry& bm = mb.query(b, std::min(bb, 12), 80, true);
                                if (bm.found) {
                                    int tot = static_cast<int>(am.cost) + static_cast<int>(bm.cost) +
                                              1 + d_cost;
                                    if (tot < best.cost) {
                                        best = {tot, EDGE_ROOT_FACTOR, a, b, sc.delta, sc.sub_d};
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Evaluate top 3 partial-smooth factor pairs v = rem * S (prioritizing square rem = r^2 and small rem).
        std::sort(part_smooth.begin(), part_smooth.end(),
                  [](const SmoothCand& a, const SmoothCand& b) {
                      i64 ra = exact_isqrt(a.rem);
                      i64 rb = exact_isqrt(b.rem);
                      bool sq_a = (a.rem > 1 && static_cast<i128>(ra) * ra == static_cast<i128>(a.rem));
                      bool sq_b = (b.rem > 1 && static_cast<i128>(rb) * rb == static_cast<i128>(b.rem));
                      if (sq_a != sq_b) return sq_a > sq_b;
                      if (a.rem != b.rem) return a.rem < b.rem;
                      return a.c_cost_est < b.c_cost_est;
                  });
        const size_t n_part = std::min<size_t>(part_smooth.size(), 3);
        for (size_t idx = 0; idx < n_part; ++idx) {
            const auto& sc = part_smooth[idx];
            if (sc.rem > 1000000000LL) {
                i64 r = exact_isqrt(sc.rem);
                if (static_cast<i128>(r) * r != static_cast<i128>(sc.rem)) continue;
            }
            int d_cost = 0;
            if (sc.delta > 0) {
                int db = best.cost - 4;
                if (db < 0) continue;
                const MemoEntry& dm = mb.query(sc.delta, std::min(db, 6), 64, false);
                if (!dm.found) continue;
                d_cost = static_cast<int>(dm.cost) + 1;
            }
            int sb = best.cost - d_cost - 2;
            if (sb < 0) continue;
            const MemoEntry& sm = mb.query(sc.smooth_part, std::min(sb, 12), 80, true);
            if (!sm.found) continue;
            int rb = best.cost - d_cost - 1 - static_cast<int>(sm.cost) - 1;
            if (rb < 0) continue;
            const MemoEntry& rm = mb.query(sc.rem, std::min(rb, 12), 80, false);
            if (!rm.found) continue;
            int tot = static_cast<int>(rm.cost) + static_cast<int>(sm.cost) + 1 + d_cost;
            if (tot < best.cost) {
                best = {tot, EDGE_ROOT_FACTOR, sc.rem, sc.smooth_part, sc.delta, sc.sub_d};
            }
        }
    }

    return best;
}

static inline int bitlen64(i64 x) {
    if (x <= 0) return 0;
    return 64 - __builtin_clzll(static_cast<u64>(x));
}

// Fast two-pass pairwise edge discovery into target `i` (value `Ti`) from ALL sources `j != i`.
// Pass 1: O(1)/microsecond exact checks (self-ops + B/R1/R2) and candidate collection across all j.
// Pass 2: Full MiniBeam evaluation ONLY on the top promising candidates (with per-parent diversity).
static void discover_pair_edges_for_target(
    MiniBeam& mb,
    const std::vector<i64>& uncovered,
    int target_idx,  // 1..M
    int root_cost,
    std::vector<EdgeSpec>& specs,
    std::vector<DirEdge>& base_edges,
    int& best_in_cost) {
    if (root_cost <= 1) return;
    const int M = static_cast<int>(uncovered.size());
    const i64 Ti = uncovered[target_idx - 1];
    const i64 vl = mb.vl;
    const i128 vl128 = static_cast<i128>(vl);
    const int ti_bits = bitlen64(Ti);

    std::vector<EdgeSpec> best_from_j(M + 1);
    for (int j = 1; j <= M; ++j) best_from_j[j].cost = root_cost;

    struct RawCand {
        int j;
        EdgeKind kind;
        i64 p1;
        i64 p2;
        i64 delta;
        bool sub_d;
        int est_score;
    };
    std::vector<RawCand> cands;
    cands.reserve(256);

    auto fast_bits_est = [&](i64 val) -> int {
        if (val <= 1) return 0;
        int c2 = mb.fast_cost_le2(val);
        if (c2 <= 2) return c2 * 6;
        return 14 + bitlen64(val);
    };

    for (int j = 1; j <= M; ++j) {
        if (j == target_idx) continue;
        const i64 Tj = uncovered[j - 1];
        EdgeSpec& bj = best_from_j[j];

        // 0. Exact 1-op self operations
        if (static_cast<i128>(Tj) + static_cast<i128>(Tj) == static_cast<i128>(Ti)) {
            bj = {1, EDGE_SELF_DOUBLE, 0, 0, 0, false};
            continue;
        }
        if (static_cast<i128>(Tj) * static_cast<i128>(Tj) == static_cast<i128>(Ti)) {
            bj = {1, EDGE_SELF_SQUARE, 0, 0, 0, false};
            continue;
        }

        // (a) Additive / Subtractive: Ti = Tj +- delta
        {
            bool add = (Ti > Tj);
            i64 delta = add ? (Ti - Tj) : (Tj - Ti);
            int c2 = mb.fast_cost_le2(delta);
            if (c2 <= 2 && c2 + 1 < bj.cost) {
                const MemoEntry& dm = mb.query(delta, c2, 64, false);
                if (dm.found && static_cast<int>(dm.cost) + 1 < bj.cost) {
                    bj = {static_cast<int>(dm.cost) + 1, add ? EDGE_ADD_DELTA : EDGE_SUB_DELTA,
                          0, 0, delta, !add};
                }
            } else if (delta <= (Ti >> 2) || delta <= 1000000LL) {
                int est = 6 + fast_bits_est(delta);
                cands.push_back({j, add ? EDGE_ADD_DELTA : EDGE_SUB_DELTA, 0, 0, delta, !add, est});
            }
        }
        if (bj.cost <= 1) continue;

        // (b) Integer Scaling + Offset: Ti = q * Tj +- delta (q >= 2, q * Tj <= vl)
        if (static_cast<i128>(Tj) * 2 <= vl128) {
            i64 q0 = (Ti + Tj / 2) / Tj;
            if (q0 < 2) q0 = 2;
            i64 q_cands[3] = {q0 - 1, q0, q0 + 1};
            for (i64 q : q_cands) {
                if (q < 2) continue;
                i128 base128 = static_cast<i128>(q) * static_cast<i128>(Tj);
                if (base128 > vl128) continue;
                i64 base = static_cast<i64>(base128);
                bool sub_d = (base > Ti);
                i64 delta = sub_d ? (base - Ti) : (Ti - base);

                int q_fast = (q == 2) ? 0 : mb.fast_cost_le2(q);
                int d_fast = (delta == 0) ? 0 : mb.fast_cost_le2(delta);
                if (q_fast <= 2 && d_fast <= 2) {
                    int base_ops = (q == 2) ? 1 : (q_fast + 1);
                    int tot = base_ops + (delta > 0 ? (d_fast + 1) : 0);
                    if (tot < bj.cost) {
                        if (q > 2) mb.query(q, q_fast, 64, false);
                        if (delta > 0) mb.query(delta, d_fast, 64, false);
                        bj = {tot, EDGE_MUL_OFFSET, q, 0, delta, sub_d};
                    }
                    continue;
                }
                if (delta == 0) {
                    int est = 6 + ((q == 2) ? 0 : fast_bits_est(q));
                    cands.push_back({j, EDGE_MUL_OFFSET, q, 0, 0, false, est});
                } else if ((delta <= (Ti >> 4) || delta <= 1000000LL) &&
                           (q <= 1000000LL || q_fast <= 2)) {
                    int est = 12 + ((q == 2) ? 0 : fast_bits_est(q)) + fast_bits_est(delta);
                    cands.push_back({j, EDGE_MUL_OFFSET, q, 0, delta, sub_d, est});
                }
            }
        }
        if (bj.cost <= 1) continue;

        // (c) Exact Divisor + Offset: Ti = (Tj / d) +- delta (d >= 2, Tj % d == 0)
        if (Tj > Ti) {
            i64 d0 = (Tj + Ti / 2) / Ti;
            if (d0 < 2) d0 = 2;
            i64 d_cands[3] = {d0 - 1, d0, d0 + 1};
            for (i64 d : d_cands) {
                if (d < 2 || d > Tj || (Tj % d) != 0) continue;
                i64 base = Tj / d;
                bool sub_d = (base > Ti);
                i64 delta = sub_d ? (base - Ti) : (Ti - base);

                int d_fast = mb.fast_cost_le2(d);
                int off_fast = (delta == 0) ? 0 : mb.fast_cost_le2(delta);
                if (d_fast <= 2 && off_fast <= 2) {
                    int tot = (d_fast + 1) + (delta > 0 ? (off_fast + 1) : 0);
                    if (tot < bj.cost) {
                        mb.query(d, d_fast, 64, false);
                        if (delta > 0) mb.query(delta, off_fast, 64, false);
                        bj = {tot, EDGE_DIV_OFFSET, 0, d, delta, sub_d};
                    }
                    continue;
                }
                if (delta == 0 || ((delta <= (Ti >> 4) || delta <= 1000000LL) &&
                                   (d <= 1000000LL || d_fast <= 2))) {
                    int est = 6 + (delta > 0 ? 6 : 0) + fast_bits_est(d) + fast_bits_est(delta);
                    cands.push_back({j, EDGE_DIV_OFFSET, 0, d, delta, sub_d, est});
                }
            }
        }
        if (bj.cost <= 2) continue;

        // (d) Rational Scaling: (p / d) * Tj +- delta for 2 <= d <= 64, gcd(p, d) == 1.
        // Since gcd(p, d) == 1, both Order A ((p*Tj)%d == 0) and Order B (Tj%d == 0) require Tj%d == 0.
        for (int d = 2; d <= 64; ++d) {
            if (Tj < d || (Tj % d) != 0) continue;
            const i64 q_div = Tj / d;
            const int d_fast = mb.fast_cost_le2(d);
            const int d_est = (d_fast <= 2) ? (d_fast * 6) : (14 + bitlen64(d));

            i64 p0 = static_cast<i64>((static_cast<i128>(Ti) * d + Tj / 2) / Tj);
            if (p0 < 1) p0 = 1;
            i64 p_cands[3] = {p0 - 1, p0, p0 + 1};
            for (i64 p : p_cands) {
                if (p < 1) continue;
                if (fast_gcd(p, d) != 1) continue;
                i128 base128 = static_cast<i128>(q_div) * static_cast<i128>(p);
                if (base128 < 1 || base128 > vl128) continue;
                i64 base = static_cast<i64>(base128);
                bool ok_b = true;
                bool ok_a = (static_cast<i128>(p) * static_cast<i128>(Tj) <= vl128);
                if (!ok_b && !ok_a) continue;

                bool sub_d = (base > Ti);
                i64 delta = sub_d ? (base - Ti) : (Ti - base);
                EdgeKind ek = (p == 1) ? EDGE_DIV_OFFSET : (ok_b ? EDGE_RAT_DIVMUL : EDGE_RAT_MULDIV);

                int p_fast = (p <= 2) ? 0 : mb.fast_cost_le2(p);
                int off_fast = (delta == 0) ? 0 : mb.fast_cost_le2(delta);
                if (d_fast <= 2 && p_fast <= 2 && off_fast <= 2) {
                    int mul_ops = (p == 1) ? 0 : (p == 2 ? 1 : (p_fast + 1));
                    int tot = (d_fast + 1) + mul_ops + (delta > 0 ? (off_fast + 1) : 0);
                    if (tot < bj.cost) {
                        mb.query(d, d_fast, 64, false);
                        if (p > 2) mb.query(p, p_fast, 64, false);
                        if (delta > 0) mb.query(delta, off_fast, 64, false);
                        bj = {tot, ek, p, d, delta, sub_d};
                    }
                    continue;
                }
                if (delta == 0) {
                    if (p <= 1000000LL || p_fast <= 2) {
                        int est = 12 + d_est + ((p <= 2) ? 0 : fast_bits_est(p));
                        cands.push_back({j, ek, p, d, 0, false, est});
                    }
                } else if ((delta <= (Ti >> 6) || delta <= 100000LL) &&
                           (p <= 100000LL || p_fast <= 2)) {
                    int est = 18 + d_est + ((p <= 2) ? 0 : fast_bits_est(p)) + fast_bits_est(delta);
                    cands.push_back({j, ek, p, d, delta, sub_d, est});
                }
            }
        }
    }

    // Pass 2: Evaluate top-16 most promising candidates with MiniBeam (at most 2 per source j).
    if (!cands.empty()) {
        std::sort(cands.begin(), cands.end(),
                  [](const RawCand& a, const RawCand& b) { return a.est_score < b.est_score; });
        std::vector<uint8_t> tried_j(M + 1, 0);
        int evaluated = 0;
        const int max_eval = (ti_bits <= 32) ? 18 : 14;

        for (const auto& c : cands) {
            if (evaluated >= max_eval) break;
            if (tried_j[c.j] >= 2) continue;
            EdgeSpec& bj = best_from_j[c.j];
            if (bj.cost <= 2) continue;
            ++tried_j[c.j];
            ++evaluated;

            if (c.kind == EDGE_ADD_DELTA || c.kind == EDGE_SUB_DELTA) {
                int bud = std::min(bj.cost - 2, 12);
                if (bud < 0) continue;
                const MemoEntry& dm = mb.query(c.delta, bud, 80, true);
                if (dm.found && static_cast<int>(dm.cost) + 1 < bj.cost) {
                    bj = {static_cast<int>(dm.cost) + 1, c.kind, 0, 0, c.delta, c.sub_d};
                }
            } else if (c.kind == EDGE_MUL_OFFSET) {
                int base_ops = 0;
                if (c.p1 == 2) {
                    base_ops = 1;
                } else {
                    int qb = std::min(bj.cost - (c.delta > 0 ? 2 : 1) - 1, 12);
                    if (qb < 0) continue;
                    const MemoEntry& qm = mb.query(c.p1, qb, 80, true);
                    if (!qm.found) continue;
                    base_ops = static_cast<int>(qm.cost) + 1;
                }
                if (c.delta == 0) {
                    if (base_ops < bj.cost) bj = {base_ops, EDGE_MUL_OFFSET, c.p1, 0, 0, false};
                } else {
                    int db = std::min(bj.cost - base_ops - 2, 12);
                    if (db < 0) continue;
                    const MemoEntry& dm = mb.query(c.delta, db, 80, true);
                    if (dm.found && base_ops + static_cast<int>(dm.cost) + 1 < bj.cost) {
                        bj = {base_ops + static_cast<int>(dm.cost) + 1, EDGE_MUL_OFFSET, c.p1, 0,
                              c.delta, c.sub_d};
                    }
                }
            } else if (c.kind == EDGE_DIV_OFFSET) {
                int db_div = std::min(bj.cost - (c.delta > 0 ? 2 : 1) - 1, 10);
                if (db_div < 0) continue;
                const MemoEntry& dvm = mb.query(c.p2, db_div, 72, true);
                if (!dvm.found) continue;
                int base_ops = static_cast<int>(dvm.cost) + 1;
                if (c.delta == 0) {
                    if (base_ops < bj.cost) bj = {base_ops, EDGE_DIV_OFFSET, 0, c.p2, 0, false};
                } else {
                    int ob = std::min(bj.cost - base_ops - 2, 10);
                    if (ob < 0) continue;
                    const MemoEntry& om = mb.query(c.delta, ob, 72, true);
                    if (om.found && base_ops + static_cast<int>(om.cost) + 1 < bj.cost) {
                        bj = {base_ops + static_cast<int>(om.cost) + 1, EDGE_DIV_OFFSET, 0, c.p2,
                              c.delta, c.sub_d};
                    }
                }
            } else if (c.kind == EDGE_RAT_DIVMUL || c.kind == EDGE_RAT_MULDIV) {
                int d_bud = std::min(bj.cost - 3, 6);
                if (d_bud < 0) continue;
                const MemoEntry& dm = mb.query(c.p2, d_bud, 64, false);
                if (!dm.found) continue;
                int d_ops = static_cast<int>(dm.cost) + 1;

                int mul_ops = 0;
                if (c.p1 == 2) {
                    mul_ops = 1;
                } else if (c.p1 > 2) {
                    int pb = std::min(bj.cost - d_ops - (c.delta > 0 ? 2 : 1) - 1, 10);
                    if (pb < 0) continue;
                    const MemoEntry& pm = mb.query(c.p1, pb, 72, true);
                    if (!pm.found) continue;
                    mul_ops = static_cast<int>(pm.cost) + 1;
                }
                int base_ops = d_ops + mul_ops;
                if (c.delta == 0) {
                    if (base_ops < bj.cost) bj = {base_ops, c.kind, c.p1, c.p2, 0, false};
                } else {
                    int ob = std::min(bj.cost - base_ops - 2, 10);
                    if (ob < 0) continue;
                    const MemoEntry& om = mb.query(c.delta, ob, 72, true);
                    if (om.found && base_ops + static_cast<int>(om.cost) + 1 < bj.cost) {
                        bj = {base_ops + static_cast<int>(om.cost) + 1, c.kind, c.p1, c.p2, c.delta,
                              c.sub_d};
                    }
                }
            }
        }
    }

    for (int j = 1; j <= M; ++j) {
        if (j == target_idx) continue;
        const EdgeSpec& pe = best_from_j[j];
        if (pe.kind != EDGE_NONE && pe.cost < root_cost) {
            if (pe.cost < best_in_cost) best_in_cost = pe.cost;
            int sidx = static_cast<int>(specs.size());
            specs.push_back(pe);
            base_edges.push_back({j, target_idx, pe.cost, sidx});
        }
    }
}

// ---------- Edge Code Emitter ----------

// Emit `edge` deriving node value `target_val` into `dest` register (with parent in `parent_reg`).
// Invariant: `dest` is NOT in B and NOT s0/s1 (except leaf shortcut when edge supports s0).
// Safe even when `dest == parent_reg`!
static void emit_edge(MiniBeam& mb, const EdgeSpec& edge, i64 target_val, uint8_t parent_reg,
                      uint8_t dest, std::vector<Instr>& prog) {
    auto emit_offset = [&](i64 delta, bool sub_d) {
        if (delta == 0) return;
        uint8_t dreg = 0;
        mb.emit_value(delta, dreg, prog);
        prog.push_back({sub_d ? OP_SUB : OP_ADD, dest, dreg, dest});
    };

    switch (edge.kind) {
        case EDGE_ROOT_DICT:
            return;

        case EDGE_ROOT_DIRECT: {
            uint8_t reg = 0;
            size_t before = prog.size();
            mb.emit_value(target_val, reg, prog, 200);
            if (prog.size() > before) {
                prog.back().d = dest;
            } else if (reg != dest) {
                // Target was already in B (should have been EDGE_ROOT_DICT); nothing needed if leaf.
            }
            return;
        }

        case EDGE_ROOT_SMOOTH: {
            // param1 = v; delta = |target - v|
            uint8_t vreg = 0;
            size_t before = prog.size();
            mb.emit_value(edge.param1, vreg, prog);
            if (prog.size() > before) {
                prog.back().d = dest;
                vreg = dest;
            }
            if (edge.delta > 0) {
                uint8_t dreg = 0;
                mb.emit_value(edge.delta, dreg, prog);
                prog.push_back({edge.sub_delta ? OP_SUB : OP_ADD, vreg, dreg, dest});
            }
            return;
        }

        case EDGE_ROOT_FACTOR: {
            // param1 = a, param2 = b; dest = a * b (+- delta)
            uint8_t areg = 0;
            size_t before = prog.size();
            mb.emit_value(edge.param1, areg, prog);
            if (prog.size() > before) {
                prog.back().d = dest;
                areg = dest;
            }
            uint8_t breg = 0;
            mb.emit_value(edge.param2, breg, prog);
            prog.push_back({OP_MUL, areg, breg, dest});
            emit_offset(edge.delta, edge.sub_delta);
            return;
        }

        case EDGE_ROOT_SQ: {
            // param1 = sr; dest = sr * sr (+- delta)
            uint8_t rreg = 0;
            mb.emit_value(edge.param1, rreg, prog);
            prog.push_back({OP_MUL, rreg, rreg, dest});
            emit_offset(edge.delta, edge.sub_delta);
            return;
        }

        case EDGE_SELF_DOUBLE:
            prog.push_back({OP_ADD, parent_reg, parent_reg, dest});
            return;

        case EDGE_SELF_SQUARE:
            prog.push_back({OP_MUL, parent_reg, parent_reg, dest});
            return;

        case EDGE_ADD_DELTA: {
            uint8_t dreg = 0;
            mb.emit_value(edge.delta, dreg, prog);
            prog.push_back({OP_ADD, parent_reg, dreg, dest});
            return;
        }

        case EDGE_SUB_DELTA: {
            uint8_t dreg = 0;
            mb.emit_value(edge.delta, dreg, prog);
            prog.push_back({OP_SUB, parent_reg, dreg, dest});
            return;
        }

        case EDGE_MUL_OFFSET: {
            if (edge.param1 == 2) {
                prog.push_back({OP_ADD, parent_reg, parent_reg, dest});
            } else {
                uint8_t qreg = 0;
                mb.emit_value(edge.param1, qreg, prog);
                prog.push_back({OP_MUL, parent_reg, qreg, dest});
            }
            emit_offset(edge.delta, edge.sub_delta);
            return;
        }

        case EDGE_DIV_OFFSET: {
            uint8_t divreg = 0;
            mb.emit_value(edge.param2, divreg, prog);
            prog.push_back({OP_DIV, parent_reg, divreg, dest});
            emit_offset(edge.delta, edge.sub_delta);
            return;
        }

        case EDGE_RAT_DIVMUL: {
            // Order B: (parent / d) * p +- delta
            uint8_t divreg = 0;
            mb.emit_value(edge.param2, divreg, prog);
            prog.push_back({OP_DIV, parent_reg, divreg, dest});
            if (edge.param1 == 2) {
                prog.push_back({OP_ADD, dest, dest, dest});
            } else if (edge.param1 > 2) {
                uint8_t preg = 0;
                mb.emit_value(edge.param1, preg, prog);
                prog.push_back({OP_MUL, dest, preg, dest});
            }
            emit_offset(edge.delta, edge.sub_delta);
            return;
        }

        case EDGE_RAT_MULDIV: {
            // Order A: (parent * p) / d +- delta
            uint8_t cur_reg = parent_reg;
            if (edge.param1 == 2) {
                prog.push_back({OP_ADD, parent_reg, parent_reg, dest});
                cur_reg = dest;
            } else if (edge.param1 > 2) {
                uint8_t preg = 0;
                mb.emit_value(edge.param1, preg, prog);
                prog.push_back({OP_MUL, parent_reg, preg, dest});
                cur_reg = dest;
            }
            uint8_t divreg = 0;
            mb.emit_value(edge.param2, divreg, prog);
            prog.push_back({OP_DIV, cur_reg, divreg, dest});
            emit_offset(edge.delta, edge.sub_delta);
            return;
        }

        default: {
            uint8_t reg = 0;
            size_t before = prog.size();
            mb.emit_value(target_val, reg, prog);
            if (prog.size() > before) prog.back().d = dest;
            return;
        }
    }
}

// ---------- Full Relation-DAG Solve for One Base Dictionary Config ----------

static std::vector<Instr> solve_with_dict(const Puzzle& p, const std::vector<i64>& uncovered,
                                          int K_base, i64 max_d, bool small_bias) {
    MiniBeam mb(p);
    if (!mb.build_base_dict(K_base, max_d, small_bias, uncovered)) return {};

    const int M = static_cast<int>(uncovered.size());
    const i64 vl = p.value_limit;

    // 1. Discover ROOT -> target edges.
    std::vector<EdgeSpec> specs;
    specs.reserve(static_cast<size_t>(M * M + 256));
    std::vector<DirEdge> base_edges;
    base_edges.reserve(static_cast<size_t>(M * M + 256));

    std::vector<EdgeSpec> root_target_spec(M + 1);
    std::vector<int> best_in_target(M + 1, INF_COST);

    for (int i = 1; i <= M; ++i) {
        EdgeSpec re = find_best_root_edge(mb, uncovered[i - 1], 200);
        root_target_spec[i] = re;
        best_in_target[i] = re.cost;
        int sidx = static_cast<int>(specs.size());
        specs.push_back(re);
        base_edges.push_back({0, i, re.cost, sidx});
    }

    // 2. Discover pairwise directed edges T_j -> T_i (j != i) via fast two-pass pruning.
    for (int i = 1; i <= M; ++i) {
        discover_pair_edges_for_target(mb, uncovered, i, root_target_spec[i].cost, specs,
                                       base_edges, best_in_target[i]);
    }

    // 3. Discover shared near-GCD virtual nodes g = gcd(Ti + s1, Tj + s2) >= 100.
    struct VirtCand {
        i64 g = 0;
        int hits = 0;
        EdgeSpec root_spec;
        std::vector<std::pair<int, EdgeSpec>> out_edges;  // (target_idx 1..M, edge g -> target)
        std::vector<std::pair<int, EdgeSpec>> in_edges;   // (target_idx 1..M, edge target -> g)
        int est_saving = 0;
    };

    std::vector<VirtCand> profitable_virt;
    if (M >= 2) {
        FlatValMap<uint32_t> g_hits;
        g_hits.init(1024);
        std::vector<i64> g_list;
        g_list.reserve(512);

        for (int i = 0; i < M; ++i) {
            const i64 Ti = uncovered[i];
            for (int j = i + 1; j < M; ++j) {
                const i64 Tj = uncovered[j];
                for (int s1 = -4; s1 <= 4; ++s1) {
                    i64 a = Ti + s1;
                    if (a < 100) continue;
                    for (int s2 = -4; s2 <= 4; ++s2) {
                        i64 b = Tj + s2;
                        if (b < 100) continue;
                        i64 g = fast_gcd(a, b);
                        if (g < 100 || g > vl) continue;
                        if (g == a || g == b) continue;
                        if (mb.dict_map.find(g) != nullptr) continue;
                        if (std::binary_search(uncovered.begin(), uncovered.end(), g)) continue;
                        if (uint32_t* cnt = g_hits.find_mut(g)) {
                            ++(*cnt);
                        } else {
                            g_hits.insert_if_absent(g, 1);
                            g_list.push_back(g);
                        }
                    }
                }
            }
        }

        if (!g_list.empty()) {
            // Rank and select up to 48 candidates by hits*log(g) + up to 20 by largest g.
            std::vector<std::pair<double, i64>> by_score;
            by_score.reserve(g_list.size());
            for (i64 g : g_list) {
                uint32_t h = *g_hits.find(g);
                by_score.push_back({static_cast<double>(h) * std::log2(static_cast<double>(g)), g});
            }
            std::sort(by_score.begin(), by_score.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

            std::vector<i64> selected_g;
            FlatValMap<uint8_t> picked;
            picked.init(128);
            for (size_t k = 0; k < by_score.size() && k < 20; ++k) {
                if (picked.insert_if_absent(by_score[k].second, 1)) {
                    selected_g.push_back(by_score[k].second);
                }
            }
            std::sort(g_list.begin(), g_list.end(), std::greater<i64>());
            for (size_t k = 0; k < g_list.size() && k < 10; ++k) {
                if (picked.insert_if_absent(g_list[k], 1)) {
                    selected_g.push_back(g_list[k]);
                }
            }

            const i128 vl128 = static_cast<i128>(vl);
            for (i64 g : selected_g) {
                VirtCand vc;
                vc.g = g;
                int direct_g = mb.cost_guaranteed(g, 16, 96);
                vc.root_spec = {direct_g, EDGE_ROOT_DIRECT, 0, 0, 0, false};
                int min_g_in = vc.root_spec.cost;

                // Also check exact division T_j -> g (g = T_j / d)
                for (int j = 1; j <= M; ++j) {
                    i64 Tj = uncovered[j - 1];
                    if (Tj > g && (Tj % g) == 0) {
                        i64 d = Tj / g;
                        if (d > 1000000LL && mb.fast_cost_le2(d) > 2) continue;
                        const MemoEntry& dm = mb.query(d, std::min(min_g_in - 2, 10), 64, true);
                        if (dm.found && static_cast<int>(dm.cost) + 1 < vc.root_spec.cost) {
                            EdgeSpec e = {static_cast<int>(dm.cost) + 1, EDGE_DIV_OFFSET, 0, d, 0,
                                          false};
                            vc.in_edges.push_back({j, e});
                            if (e.cost < min_g_in) min_g_in = e.cost;
                        }
                    }
                }

                // Evaluate edges g -> T_i
                int saving = 0;
                for (int i = 1; i <= M; ++i) {
                    const i64 Ti = uncovered[i - 1];
                    i64 q0 = (Ti + g / 2) / g;
                    if (q0 < 1) q0 = 1;
                    EdgeSpec best_gi;
                    best_gi.cost = best_in_target[i];

                    i64 qc[3] = {q0 - 1, q0, q0 + 1};
                    for (i64 q : qc) {
                        if (q < 1) continue;
                        i128 base128 = static_cast<i128>(g) * static_cast<i128>(q);
                        if (base128 > vl128) continue;
                        i64 base = static_cast<i64>(base128);
                        bool sub_d = (base > Ti);
                        i64 delta = sub_d ? (base - Ti) : (Ti - base);
                        if (delta > 64 && delta > (g >> 4)) continue;
                        if (q > 1000000LL && delta > 4) continue;

                        if (q == 1) {
                            if (delta == 0) continue;
                            int bud = best_gi.cost - 2;
                            if (bud < 0) continue;
                            const MemoEntry& dm = mb.query(delta, std::min(bud, 8), 64, false);
                            if (dm.found && static_cast<int>(dm.cost) + 1 < best_gi.cost) {
                                best_gi = {static_cast<int>(dm.cost) + 1,
                                           sub_d ? EDGE_SUB_DELTA : EDGE_ADD_DELTA, 0, 0, delta,
                                           sub_d};
                            }
                        } else {
                            int base_ops = 0;
                            if (q == 2) {
                                base_ops = 1;
                            } else {
                                int qb = best_gi.cost - (delta > 0 ? 2 : 1) - 1;
                                if (qb < 0) continue;
                                const MemoEntry& qm = mb.query(q, std::min(qb, 10), 64, true);
                                if (!qm.found) continue;
                                base_ops = static_cast<int>(qm.cost) + 1;
                            }
                            if (delta == 0) {
                                if (base_ops < best_gi.cost) {
                                    best_gi = {base_ops, EDGE_MUL_OFFSET, q, 0, 0, false};
                                }
                            } else {
                                int db = best_gi.cost - base_ops - 2;
                                if (db < 0) continue;
                                const MemoEntry& dm = mb.query(delta, std::min(db, 8), 64, false);
                                if (dm.found && base_ops + static_cast<int>(dm.cost) + 1 < best_gi.cost) {
                                    best_gi = {base_ops + static_cast<int>(dm.cost) + 1,
                                               EDGE_MUL_OFFSET, q, 0, delta, sub_d};
                                }
                            }
                        }
                    }

                    if (best_gi.kind != EDGE_NONE && best_gi.cost < best_in_target[i]) {
                        saving += (best_in_target[i] - best_gi.cost);
                        vc.out_edges.push_back({i, best_gi});
                    }
                }

                vc.est_saving = saving - min_g_in;
                if (vc.out_edges.size() >= 2 && vc.est_saving > 0) {
                    // Refine root edge of profitable virtual g with smooth sieve.
                    EdgeSpec refined = find_best_root_edge(mb, g, 120);
                    if (refined.cost < vc.root_spec.cost) {
                        vc.est_saving += (vc.root_spec.cost - refined.cost);
                        vc.root_spec = refined;
                    }
                    profitable_virt.push_back(std::move(vc));
                }
            }

            std::sort(profitable_virt.begin(), profitable_virt.end(),
                      [](const VirtCand& a, const VirtCand& b) {
                          return a.est_saving > b.est_saving;
                      });
            if (profitable_virt.size() > 14) profitable_virt.resize(14);
        }
    }

    // 4. Solve exact Chu-Liu MCA + greedy inclusion of profitable virtual nodes.
    auto build_and_solve_mca = [&](const std::vector<int>& active_v_indices,
                                   std::vector<EdgeSpec>& all_specs) -> McaResult {
        all_specs = specs;
        std::vector<DirEdge> edges = base_edges;
        const int n_nodes = M + 1 + static_cast<int>(active_v_indices.size());
        for (size_t k = 0; k < active_v_indices.size(); ++k) {
            const VirtCand& vc = profitable_virt[active_v_indices[k]];
            const int vnode = M + 1 + static_cast<int>(k);
            int rs = static_cast<int>(all_specs.size());
            all_specs.push_back(vc.root_spec);
            edges.push_back({0, vnode, vc.root_spec.cost, rs});

            for (const auto& ie : vc.in_edges) {
                int sidx = static_cast<int>(all_specs.size());
                all_specs.push_back(ie.second);
                edges.push_back({ie.first, vnode, ie.second.cost, sidx});
            }
            for (const auto& oe : vc.out_edges) {
                int sidx = static_cast<int>(all_specs.size());
                all_specs.push_back(oe.second);
                edges.push_back({vnode, oe.first, oe.second.cost, sidx});
            }
        }
        return solve_mca(n_nodes, edges);
    };

    std::vector<int> active_virt;
    std::vector<EdgeSpec> final_specs;
    McaResult best_mca = build_and_solve_mca(active_virt, final_specs);
    if (!best_mca.valid) return {};

    if (!profitable_virt.empty()) {
        std::vector<uint8_t> used_v(profitable_virt.size(), 0);
        for (int round = 0; round < 6; ++round) {
            int best_vi = -1;
            McaResult best_cand_mca = best_mca;
            std::vector<EdgeSpec> best_cand_specs;

            for (int vi = 0; vi < static_cast<int>(profitable_virt.size()); ++vi) {
                if (used_v[vi]) continue;
                std::vector<int> trial = active_virt;
                trial.push_back(vi);
                std::vector<EdgeSpec> trial_specs;
                McaResult m = build_and_solve_mca(trial, trial_specs);
                if (m.valid && m.total_cost < best_cand_mca.total_cost) {
                    best_vi = vi;
                    best_cand_mca = std::move(m);
                    best_cand_specs = std::move(trial_specs);
                }
            }
            if (best_vi < 0) break;
            used_v[best_vi] = 1;
            active_virt.push_back(best_vi);
            best_mca = std::move(best_cand_mca);
            final_specs = std::move(best_cand_specs);
        }

        // Prune any virtual node that ended up with 0 children.
        bool pruned = false;
        std::vector<int> kept_virt;
        for (size_t k = 0; k < active_virt.size(); ++k) {
            int vnode = M + 1 + static_cast<int>(k);
            bool has_child = false;
            for (int u = 1; u < static_cast<int>(best_mca.parent.size()); ++u) {
                if (best_mca.parent[u] == vnode) {
                    has_child = true;
                    break;
                }
            }
            if (has_child) kept_virt.push_back(active_virt[k]);
            else pruned = true;
        }
        if (pruned) {
            active_virt = std::move(kept_virt);
            best_mca = build_and_solve_mca(active_virt, final_specs);
            if (!best_mca.valid) return {};
        }
    }

    // 5. Liveness-Aware 48-Register Scheduling & Emission.
    const int N = M + 1 + static_cast<int>(active_virt.size());
    std::vector<i64> node_val(N, 0);
    std::vector<bool> is_virtual(N, false);
    for (int i = 1; i <= M; ++i) node_val[i] = uncovered[i - 1];
    for (size_t k = 0; k < active_virt.size(); ++k) {
        node_val[M + 1 + static_cast<int>(k)] = profitable_virt[active_virt[k]].g;
        is_virtual[M + 1 + static_cast<int>(k)] = true;
    }

    std::vector<std::vector<int>> children(N);
    for (int v = 1; v < N; ++v) {
        children[best_mca.parent[v]].push_back(v);
    }

    // Compute subtree sizes for Sethi-Ullman tie-breaking.
    std::vector<int> subtree_sz(N, 1);
    auto calc_sub = [&](auto&& self, int u) -> int {
        int s = 1;
        for (int c : children[u]) s += self(self, c);
        subtree_sz[u] = s;
        return s;
    };
    calc_sub(calc_sub, 0);

    std::vector<int> rem_children(N, 0);
    for (int u = 0; u < N; ++u) rem_children[u] = static_cast<int>(children[u].size());

    // Emit base dictionary B and simulate to track covered targets.
    std::vector<Instr> prog = mb.init_ops;
    i64 sim_regs[64];
    std::memset(sim_regs, 0, sizeof(sim_regs));
    for (size_t i = 0; i < p.starting_values.size(); ++i) sim_regs[i] = p.starting_values[i];

    std::vector<uint8_t> target_covered(M + 1, 0);
    auto mark_val = [&](i64 v) {
        auto it = std::lower_bound(uncovered.begin(), uncovered.end(), v);
        if (it != uncovered.end() && *it == v) {
            target_covered[static_cast<size_t>(it - uncovered.begin()) + 1] = 1;
        }
    };
    auto sim_instr = [&](const Instr& ins) {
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
    for (const auto& ins : prog) sim_instr(ins);

    std::vector<uint8_t> avail_regs = mb.pool_regs;
    std::vector<int> reg_of(N, -1);
    std::vector<uint8_t> scheduled(N, 0);
    scheduled[0] = 1;

    std::vector<int> ready;
    for (int c : children[0]) ready.push_back(c);

    // Pre-schedule any node already in B (permanent dictionary register).
    {
        std::vector<int> next_ready;
        for (int v : ready) {
            if (const uint8_t* dr = mb.dict_map.find(node_val[v])) {
                scheduled[v] = 1;
                reg_of[v] = *dr;
                --rem_children[0];
                for (int c : children[v]) next_ready.push_back(c);
            } else {
                next_ready.push_back(v);
            }
        }
        ready = std::move(next_ready);
    }

    auto free_parent_if_done = [&](int par) {
        if (par <= 0) return;
        if (rem_children[par] == 0 && reg_of[par] >= 0 && !mb.is_dict_reg[reg_of[par]]) {
            avail_regs.push_back(static_cast<uint8_t>(reg_of[par]));
            reg_of[par] = -1;
        }
    };

    while (!ready.empty()) {
        // Minimum-live-set heuristic selection.
        size_t pick_idx = 0;
        auto node_priority = [&](int v) -> std::tuple<int, int, int> {
            int par = best_mca.parent[v];
            bool is_leaf = (rem_children[v] == 0);
            bool par_dying = (par > 0 && reg_of[par] >= 0 && !mb.is_dict_reg[reg_of[par]] &&
                              rem_children[par] == 1);
            int par_rem = (par > 0) ? rem_children[par] : 999;

            if (is_leaf && !is_virtual[v] && target_covered[v]) return {0, 0, 0};
            if (is_leaf && par_dying) return {1, 0, subtree_sz[v]};
            if (is_leaf) return {2, par_rem, subtree_sz[v]};
            if (par_dying) return {3, 0, subtree_sz[v]};
            return {4, par_rem, subtree_sz[v]};
        };

        auto best_key = node_priority(ready[0]);
        for (size_t i = 1; i < ready.size(); ++i) {
            auto k = node_priority(ready[i]);
            if (k < best_key) {
                best_key = k;
                pick_idx = i;
            }
        }

        int v = ready[pick_idx];
        ready[pick_idx] = ready.back();
        ready.pop_back();
        scheduled[v] = 1;

        int par = best_mca.parent[v];
        bool is_leaf = (rem_children[v] == 0);

        // If v is an already-covered leaf target (or a dictionary constant), skip emission!
        if (const uint8_t* dr = mb.dict_map.find(node_val[v])) {
            reg_of[v] = *dr;
            --rem_children[par];
            free_parent_if_done(par);
            for (int c : children[v]) ready.push_back(c);
            continue;
        }
        if (is_leaf && !is_virtual[v] && target_covered[v]) {
            --rem_children[par];
            free_parent_if_done(par);
            continue;
        }

        // Determine edge to emit (fall back to ROOT if parent was previously evicted).
        EdgeSpec edge = final_specs[best_mca.in_spec_idx[v]];
        uint8_t parent_reg = (par > 0 && reg_of[par] >= 0) ? static_cast<uint8_t>(reg_of[par]) : 0;
        if (par > 0 && reg_of[par] < 0) {
            edge = is_virtual[v] ? find_best_root_edge(mb, node_val[v], 140) : root_target_spec[v];
            parent_reg = 0;
        }

        // Allocate physical destination register.
        bool reused_parent = false;
        bool popped_from_avail = false;
        bool using_s0_leaf = false;
        uint8_t dest = mb.s0;

        const bool par_dying = (par > 0 && reg_of[par] >= 0 && !mb.is_dict_reg[reg_of[par]] &&
                                rem_children[par] == 1);

        if (par_dying) {
            dest = static_cast<uint8_t>(reg_of[par]);
            reused_parent = true;
        } else if (!avail_regs.empty()) {
            dest = avail_regs.back();
            avail_regs.pop_back();
            popped_from_avail = true;
        } else {
            // Live set reached pool cap: evict live non-dict node (other than par) whose next
            // consumer is furthest away (largest rem_children, then largest subtree).
            int evict_u = -1;
            std::pair<int, int> evict_score = {-1, -1};
            for (int u = 1; u < N; ++u) {
                if (u == par || reg_of[u] < 0 || mb.is_dict_reg[reg_of[u]]) continue;
                std::pair<int, int> sc = {rem_children[u], subtree_sz[u]};
                if (sc > evict_score) {
                    evict_score = sc;
                    evict_u = u;
                }
            }
            if (evict_u >= 0) {
                dest = static_cast<uint8_t>(reg_of[evict_u]);
                reg_of[evict_u] = -1;
                popped_from_avail = true;  // treat as owned pool reg
            } else {
                // No evictable register (e.g. tiny register count): emit leaf via MiniBeam into s0.
                edge = {INF_COST, EDGE_ROOT_DIRECT, 0, 0, 0, false};
                dest = mb.s0;
                using_s0_leaf = true;
            }
        }

        size_t before = prog.size();
        emit_edge(mb, edge, node_val[v], parent_reg, dest, prog);
        for (size_t idx = before; idx < prog.size(); ++idx) sim_instr(prog[idx]);

        // Update liveness and immediately free dead registers!
        --rem_children[par];
        if (reused_parent) {
            reg_of[par] = -1;
            if (!is_leaf && !using_s0_leaf) {
                reg_of[v] = dest;
            } else {
                avail_regs.push_back(dest);
            }
        } else {
            free_parent_if_done(par);
            if (!is_leaf && !using_s0_leaf) {
                reg_of[v] = dest;
            } else if (popped_from_avail) {
                avail_regs.push_back(dest);
            }
        }

        for (int c : children[v]) ready.push_back(c);
    }

    return prog;
}

// ---------- Top-Level Puzzle Solver ----------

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

    // Always seed with a guaranteed-valid baseline candidate.
    std::vector<Instr> best_prog = solve_baseline_fallback(p, uncovered);
    bool has_best = verify_program(p, best_prog);

    // Exact BFS for tiny puzzles (value_limit <= 32, <= 6 uncovered targets).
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
    if (R < 4 || min_K > max_K) return best_prog;

    const i64 max_t = uncovered.back();
    const int n_unc = static_cast<int>(uncovered.size());

    struct DictCfg {
        int K_base;
        i64 max_d;
        bool small_bias;
    };
    std::vector<DictCfg> configs;
    configs.reserve(6);

    auto add_cfg = [&](int k_raw, i64 md_raw, bool sb) {
        int ck = std::max(min_K, std::min(max_K, k_raw));
        i64 cmd = std::min(p.value_limit, std::max<i64>(16, md_raw));
        for (const auto& ex : configs) {
            if (ex.K_base == ck && ex.max_d == cmd && ex.small_bias == sb) return;
        }
        configs.push_back({ck, cmd, sb});
    };

    if (n_unc <= 8 || max_t <= 100000LL) {
        i64 md_s = (max_t <= 50000LL) ? max_t : 50000LL;
        add_cfg(min_K, md_s, true);
        add_cfg(12, md_s, true);
        add_cfg(18, md_s, true);
        add_cfg(24, max_t, false);
    } else if (max_t <= 1000000000LL) {
        add_cfg(34, 500000LL, false);
        add_cfg(24, 150000LL, false);
        add_cfg(18, 50000LL, true);
        add_cfg(12, 20000LL, true);
    } else {
        // Large targets: sweep large-dict + compact-dict configs (all leaving >= 8..28 live pool regs).
        add_cfg(38, 1500000LL, false);
        add_cfg(32, 1500000LL, false);
        add_cfg(24, 500000LL, false);
        add_cfg(18, 150000LL, true);
    }

    for (const auto& cfg : configs) {
        std::vector<Instr> cand = solve_with_dict(p, uncovered, cfg.K_base, cfg.max_d, cfg.small_bias);
        if (!cand.empty() && (!has_best || cand.size() < best_prog.size()) &&
            verify_program(p, cand)) {
            best_prog = std::move(cand);
            has_best = true;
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
