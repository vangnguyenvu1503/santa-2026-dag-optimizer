// OpenMP-parallel C++17 Unbounded Value-DAG Beam Search + Min-Register 48-Reg Scheduler
// Solver #9: cpp_vdag_beam (Santa 2026 - The Elf Calculator)
//
// Architecture:
//   1. Strict __int128 arithmetic safety & exact internal self-verifier matching src/verifier.py.
//   2. Value-DAG representation (nodes 0..N-1) with Backward DCE + Value Deduplication +
//      Register-Pressure-Aware 48-Reg Scheduler (Greedy Min-Live-Delta, Sethi-Ullman/Ershov
//      Subtree-Compact DFS, up to 32 randomized tie-breaking trials, safe Spill/Recompute
//      fallback, and post-schedule SSA CSE + DCE).
//   3. Hidden-Atom & Multi-Target Structure Extractor: pairwise GCD, Diff-GCD, shifted
//      near-multiple hubs T_i ~= m_i * H + e_i (|e_i| <= 2048), +/-640 segmented smooth sieve,
//      and bounded Pollard's Rho bilinear atoms m * a_i * a_j + e.
//   4. Parallel Value-DAG Beam Search over unbounded partial DAGs (no 45-reg search cap)
//      with fast remaining-targets cost estimator, immediate 1-op/2-op target covers,
//      V-wide single-target mini-beam chains (+ intermediate prefixes), global multi-target
//      helper node moves, and guided-atom chain injection.
//   5. Exact tiny BFS (max_target <= 256, n_targets <= 8) and guaranteed-valid binary fallback.
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/vdag_beam_solver.cpp -o bin/vdag_beam_solver.exe
//
// Protocol (stdin -> stdout):
//   Reads JSONL: {"id":"...", "starting_values":[...], "targets":[...], "value_limit":N, "registers":48}
//   Writes JSONL: {"id":"...", "program":[["+",0,1,2],...]}
//
// Optional CLI flags:
//   --beam-w <int>    Override base beam width (0 = default sweep {16, 32})
//   --seed <uint64>   Deterministic global seed (default: 42)
//   --test-scheduler  Unit-test mode: compile input JSONL Value-DAGs with schedule_dag_to_48

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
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

struct DagNode {
    uint64_t val = 0;
    uint16_t p1 = 0;
    uint16_t p2 = 0;
    uint8_t op = OP_INPUT;
};

// ============================================================================
// 1. Core Math, Hashing & Exact __int128 Safety
// ============================================================================

static inline u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct FastRng {
    u64 state;
    explicit FastRng(u64 s) : state(s ? s : 0x9e3779b97f4a7c15ULL) {}
    inline u64 next() { return splitmix64(state += 0x9e3779b97f4a7c15ULL); }
    inline double uniform01() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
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
    u64 ua = static_cast<u64>(a < 0 ? -a : a);
    u64 ub = static_cast<u64>(b < 0 ? -b : b);
    return static_cast<i64>(fast_ugcd(ua, ub));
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
    int bytes = 2;  // "[]"
    for (size_t k = 0; k < prog.size(); ++k) {
        if (k > 0) bytes += 1;
        // ["+",i,j,d]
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
            if (s == t) {
                already = true;
                break;
            }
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
        i64 a = regs[ins.i];
        i64 b = regs[ins.j];
        i64 res = 0;
        if (!eval_op_safe(ins.op, a, b, p.value_limit, res)) return false;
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
// 2. Fast Bounded 64-bit Factorization (Montgomery64 MR + Brent Pollard's Rho)
// ============================================================================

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
                if (x == m_neg1) {
                    comp = false;
                    break;
                }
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
            if (x == n - 1) {
                comp = false;
                break;
            }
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
    for (u64 c_raw : {1ULL, 3ULL, 5ULL, 7ULL}) {
        u64 c = M.to_mont(c_raw % n);
        u64 y = M.to_mont(2ULL % n);
        u64 q = M.one;
        u64 r = 1;
        u64 g = 1;
        u64 x = y, ys = y;
        int steps = 0;
        while (g == 1 && steps < max_steps) {
            x = y;
            for (u64 i = 0; i < r && steps < max_steps; ++i, ++steps) {
                y = M.add(M.mul(y, y), c);
            }
            u64 k = 0;
            while (k < r && g == 1 && steps < max_steps) {
                ys = y;
                u64 lim = std::min<u64>(32ULL, r - k);
                for (u64 i = 0; i < lim && steps < max_steps; ++i, ++steps) {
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
            do {
                ys = M.add(M.mul(ys, ys), c);
                u64 diff = (x > ys) ? (x - ys) : (ys - x);
                g = fast_ugcd(diff, n);
            } while (g == 1);
        }
        if (g > 1 && g < n) return g;
    }
    return 0;
}

static const std::vector<int>& small_primes_4096() {
    static const std::vector<int> primes = []() {
        std::vector<uint8_t> comp(4097, 0);
        std::vector<int> out;
        for (int i = 2; i <= 4096; ++i) {
            if (!comp[i]) {
                out.push_back(i);
                for (int j = i * i; j <= 4096; j += i) comp[j] = 1;
            }
        }
        return out;
    }();
    return primes;
}

struct FactorCache {
    std::unordered_map<u64, std::vector<u64>> cache;

    const std::vector<u64>& factor(u64 n, int rho_steps = 220) {
        auto it = cache.find(n);
        if (it != cache.end()) return it->second;
        std::vector<u64> out;
        if (n <= 1) {
            return cache.emplace(n, std::move(out)).first->second;
        }
        u64 rem = n;
        static constexpr u64 SMALL_P[] = {
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
            59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127
        };
        for (u64 p : SMALL_P) {
            if (p * p > rem) break;
            while (rem % p == 0) {
                out.push_back(p);
                rem /= p;
            }
        }
        if (rem > 1) {
            std::vector<u64> stk = {rem};
            int splits = 0;
            while (!stk.empty() && splits < 12) {
                u64 cur = stk.back();
                stk.pop_back();
                if (cur <= 1) continue;
                if (is_prime64(cur)) {
                    out.push_back(cur);
                    continue;
                }
                u64 d = pollard_rho_bounded(cur, rho_steps);
                if (d == 0 || d == cur) {
                    out.push_back(cur);  // composite cofactor kept safely
                } else {
                    ++splits;
                    stk.push_back(d);
                    stk.push_back(cur / d);
                }
            }
            for (u64 left : stk) {
                if (left > 1) out.push_back(left);
            }
        }
        std::sort(out.begin(), out.end());
        if (cache.size() > 8192) cache.clear();
        return cache.emplace(n, std::move(out)).first->second;
    }
};

// ============================================================================
// 3. Post-Schedule SSA CSE + Backward DCE & Guaranteed Binary Fallback
// ============================================================================

static std::vector<Instr> post_cse_dce_program(const Puzzle& p, const std::vector<Instr>& prog) {
    if (prog.empty()) return prog;
    const int R = p.registers;
    const size_t n = prog.size();

    // Forward simulation + live-register SSA CSE:
    // If an instruction computes a value already live in some register r, rewrite later
    // readers of d to read r until d or r is overwritten. Even simpler: lift to SSA Value DAG,
    // deduplicate identical live values, backward DCE, and keep original registers if shorter!
    struct SimStep {
        i64 res = 0;
        bool valid = true;
    };
    std::vector<SimStep> steps(n);
    std::vector<std::array<int, 64>> def_step_before(n);
    std::array<i64, 64> regs{};
    std::array<int, 64> cur_def{};
    cur_def.fill(-2);  // -2 = undef, -1 = starting_value

    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        regs[i] = p.starting_values[i];
        cur_def[i] = -1;
    }

    // Also try greedy live-register CSE rewriting:
    // If instruction k produces a value V already present in reg r != d, and we can track
    // alias[d] = r (resetting whenever d or r is written), we can drop instruction k if
    // target coverage is already satisfied!
    // First, exact Backward DCE on the 48-reg program:
    std::vector<i64> targets_sorted = p.targets;
    std::sort(targets_sorted.begin(), targets_sorted.end());
    targets_sorted.erase(std::unique(targets_sorted.begin(), targets_sorted.end()), targets_sorted.end());

    auto run_dce = [&](const std::vector<Instr>& in_prog) -> std::vector<Instr> {
        const size_t m = in_prog.size();
        std::array<i64, 64> rval{};
        std::array<int, 64> last_writer{};
        last_writer.fill(-1);
        std::vector<std::pair<int, int>> parents(m, {-1, -1});
        std::vector<i64> out_val(m, 0);

        std::unordered_set<i64> covered;
        for (i64 s : p.starting_values) covered.insert(s);
        for (size_t i = 0; i < p.starting_values.size(); ++i) rval[i] = p.starting_values[i];

        std::vector<uint8_t> needed(m, 0);
        for (size_t k = 0; k < m; ++k) {
            const Instr& ins = in_prog[k];
            i64 res = 0;
            if (!eval_op_safe(ins.op, rval[ins.i], rval[ins.j], p.value_limit, res)) {
                return in_prog;
            }
            parents[k] = {last_writer[ins.i], last_writer[ins.j]};
            out_val[k] = res;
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

        // Only remove dead instructions that don't clobber a register still read later!
        // Because removing a dead write to reg d exposes an OLDER value in d; if nothing
        // after k reads d before d is next written, removing k is 100% safe!
        std::vector<Instr> pruned;
        pruned.reserve(m);
        for (size_t k = 0; k < m; ++k) {
            if (needed[k]) pruned.push_back(in_prog[k]);
        }
        if (pruned.size() < in_prog.size() && verify_program_exact(p, pruned)) {
            return pruned;
        }
        return in_prog;
    };

    // Pass A: Live-value CSE (replace operand with already-live identical value, then DCE)
    std::vector<Instr> cur = prog;
    for (int iter = 0; iter < 2; ++iter) {
        std::vector<Instr> rewritten = cur;
        std::array<i64, 64> rval{};
        std::array<bool, 64> rdef{};
        for (size_t i = 0; i < p.starting_values.size(); ++i) {
            rval[i] = p.starting_values[i];
            rdef[i] = true;
        }
        // Track alias: if instruction writes value already in reg r_exist, map d -> r_exist
        std::array<int, 64> alias{};
        for (int r = 0; r < R; ++r) alias[r] = r;

        std::vector<Instr> cand;
        cand.reserve(cur.size());
        std::unordered_set<i64> covered;
        for (i64 s : p.starting_values) covered.insert(s);

        for (size_t k = 0; k < cur.size(); ++k) {
            Instr ins = cur[k];
            uint8_t ri = static_cast<uint8_t>(alias[ins.i]);
            uint8_t rj = static_cast<uint8_t>(alias[ins.j]);
            i64 res = 0;
            if (!rdef[ri] || !rdef[rj] || !eval_op_safe(ins.op, rval[ri], rval[rj], p.value_limit, res)) {
                cand = cur;
                break;
            }
            // Is `res` already live in some register r_exist?
            int r_exist = -1;
            for (int r = 0; r < R; ++r) {
                if (rdef[r] && rval[r] == res) {
                    r_exist = r;
                    break;
                }
            }
            bool needs_emit = (r_exist == -1) ||
                              (std::binary_search(targets_sorted.begin(), targets_sorted.end(), res) &&
                               covered.find(res) == covered.end());
            if (!needs_emit) {
                // Redirect any alias pointing to ins.d? Wait: only ins.d is being overwritten.
                // Check if any OTHER reg was aliased to ins.d -> cannot skip overwriting?
                // Actually if we DO NOT emit the write to ins.d, physical reg ins.d keeps its old value,
                // so any alias pointing to ins.d STILL validly sees ins.d's old value!
                // We just update alias[ins.d] = r_exist!
                alias[ins.d] = r_exist;
                continue;
            }
            // Must emit! Check if any OTHER logical reg is aliased to physical reg ins.d;
            // if so, writing physical ins.d would break that alias -> pick a non-aliased reg or abort CSE.
            bool conflict = false;
            for (int r = 0; r < R; ++r) {
                if (r != ins.d && alias[r] == ins.d) {
                    conflict = true;
                    break;
                }
            }
            if (conflict) {
                // Find a free physical register not aliased by anyone
                std::array<bool, 64> used_phys{};
                for (int r = 0; r < R; ++r) {
                    if (rdef[alias[r]]) used_phys[alias[r]] = true;
                }
                int free_r = -1;
                for (int r = 0; r < R; ++r) {
                    if (!used_phys[r]) {
                        free_r = r;
                        break;
                    }
                }
                if (free_r == -1) {
                    cand = cur;
                    break;
                }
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
        if (cand.size() < cur.size() && verify_program_exact(p, cand)) {
            cur = std::move(cand);
        }
        std::vector<Instr> dced = run_dce(cur);
        if (dced.size() < cur.size()) {
            cur = std::move(dced);
        } else {
            break;
        }
    }
    return cur;
}

static std::vector<Instr> build_binary_fallback(const Puzzle& p) {
    // Guaranteed-valid fallback: builds 1, powers of 2, and each uncovered target via binary addition.
    std::vector<Instr> prog;
    std::vector<i64> rem;
    for (i64 t : p.targets) {
        bool has = false;
        for (i64 s : p.starting_values) if (s == t) has = true;
        if (!has) rem.push_back(t);
    }
    std::sort(rem.begin(), rem.end());
    rem.erase(std::unique(rem.begin(), rem.end()), rem.end());
    if (rem.empty()) return prog;

    const int R = p.registers;
    const int r_acc = R - 1;
    const int r_one = R - 2;
    const int r_two = R - 3;

    // Build 1 in r_one
    int reg_of_1 = -1;
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        if (p.starting_values[i] == 1) reg_of_1 = static_cast<int>(i);
    }
    if (reg_of_1 == -1) {
        prog.push_back({OP_DIV, 0, 0, static_cast<uint8_t>(r_one)});
        reg_of_1 = r_one;
    }

    int reg_of_2 = -1;
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        if (p.starting_values[i] == 2) reg_of_2 = static_cast<int>(i);
    }
    if (reg_of_2 == -1 && p.value_limit >= 2) {
        prog.push_back({OP_ADD, static_cast<uint8_t>(reg_of_1), static_cast<uint8_t>(reg_of_1),
                        static_cast<uint8_t>(r_two)});
        reg_of_2 = r_two;
    }

    for (i64 t : rem) {
        if (t == 1) {
            if (reg_of_1 != r_one) continue;
            continue;
        }
        if (t == 2 && reg_of_2 >= 0) continue;
        int msb = bitlen64(t) - 1;
        // Start acc = 1
        // Actually handle MSB: bit msb is 1.
        // If msb == 1 (t == 3): 2 + 1
        if (msb == 1) {
            prog.push_back({OP_ADD, static_cast<uint8_t>(reg_of_2), static_cast<uint8_t>(reg_of_1),
                            static_cast<uint8_t>(r_acc)});
            continue;
        }
        // Start with top 2 bits in r_acc: 2 or 3
        if ((t >> (msb - 1)) & 1LL) {
            prog.push_back({OP_ADD, static_cast<uint8_t>(reg_of_2), static_cast<uint8_t>(reg_of_1),
                            static_cast<uint8_t>(r_acc)});
        } else {
            prog.push_back({OP_ADD, static_cast<uint8_t>(reg_of_1), static_cast<uint8_t>(reg_of_1),
                            static_cast<uint8_t>(r_acc)});
        }
        for (int b = msb - 2; b >= 0; --b) {
            prog.push_back({OP_ADD, static_cast<uint8_t>(r_acc), static_cast<uint8_t>(r_acc),
                            static_cast<uint8_t>(r_acc)});
            if ((t >> b) & 1LL) {
                prog.push_back({OP_ADD, static_cast<uint8_t>(r_acc), static_cast<uint8_t>(reg_of_1),
                                static_cast<uint8_t>(r_acc)});
            }
        }
    }
    return prog;
}

// ============================================================================
// 4. Value-DAG Prune/Dedup & Register-Pressure-Aware 48-Reg Scheduler
// ============================================================================

static std::vector<DagNode> prune_and_dedup_dag(const Puzzle& p, const std::vector<DagNode>& raw) {
    const size_t n_sv = p.starting_values.size();
    if (raw.size() < n_sv) return {};

    // Step 1: Value deduplication keeping earliest node (preserving 0..n_sv-1 inputs)
    std::vector<DagNode> dedup;
    dedup.reserve(raw.size());
    std::vector<uint16_t> remap(raw.size(), 0);
    std::unordered_map<uint64_t, uint16_t> val_first;
    val_first.reserve(raw.size() * 2 + 16);

    for (size_t i = 0; i < n_sv; ++i) {
        DagNode dn;
        dn.val = static_cast<uint64_t>(p.starting_values[i]);
        dn.p1 = 0;
        dn.p2 = 0;
        dn.op = OP_INPUT;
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
                          static_cast<i64>(dedup[np2].val), p.value_limit, chk)) {
            return {};
        }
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

    // Step 2: Backward DCE from earliest node covering each target
    std::vector<uint8_t> needed(dedup.size(), 0);
    for (size_t i = 0; i < n_sv; ++i) needed[i] = 1;
    for (i64 t : p.targets) {
        auto it = val_first.find(static_cast<uint64_t>(t));
        if (it == val_first.end()) return {};  // Target not covered!
        needed[it->second] = 1;
    }
    for (int i = static_cast<int>(dedup.size()) - 1; i >= static_cast<int>(n_sv); --i) {
        if (!needed[i]) continue;
        needed[dedup[i].p1] = 1;
        needed[dedup[i].p2] = 1;
    }

    // Step 3: Compact preserving topological order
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

struct ScheduleResult {
    bool valid = false;
    std::vector<Instr> program;
    int peak_live = 0;
    bool used_spill = false;
};

static std::vector<DagNode> prune_dag_only_dce(const Puzzle& p, const std::vector<DagNode>& raw) {
    const size_t n_sv = p.starting_values.size();
    if (raw.size() < n_sv) return {};

    // Validate & mark earliest node covering each target WITHOUT merging duplicate values
    // (preserves intentional re-materializations that keep peak_live <= 48!)
    std::unordered_map<uint64_t, uint16_t> first_val;
    first_val.reserve(raw.size() * 2 + 16);
    for (size_t i = 0; i < raw.size(); ++i) {
        if (i >= n_sv) {
            if (raw[i].op > 3 || raw[i].p1 >= i || raw[i].p2 >= i) return {};
            i64 chk = 0;
            if (!eval_op_safe(raw[i].op, static_cast<i64>(raw[raw[i].p1].val),
                              static_cast<i64>(raw[raw[i].p2].val), p.value_limit, chk) ||
                static_cast<uint64_t>(chk) != raw[i].val) {
                return {};
            }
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

static ScheduleResult schedule_pruned_dag(const Puzzle& p, const std::vector<DagNode>& dag,
                                          u64 rng_seed, bool allow_spill) {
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

    // Build deduplicated consumer lists and parent lists
    std::vector<std::vector<int>> consumers(N);
    std::vector<int> init_rem_consumers(N, 0);
    for (int u = n_sv; u < N; ++u) {
        int p1 = dag[u].p1;
        int p2 = dag[u].p2;
        consumers[p1].push_back(u);
        ++init_rem_consumers[p1];
        if (p2 != p1) {
            consumers[p2].push_back(u);
            ++init_rem_consumers[p2];
        }
    }

    // Compute Sethi-Ullman / Ershov register requirement bottom-up
    std::vector<int> ershov(N, 1);
    std::vector<int> cone_sz(N, 1);
    for (int u = 0; u < n_sv; ++u) {
        ershov[u] = 1;
        cone_sz[u] = 0;
    }
    for (int u = n_sv; u < N; ++u) {
        int e1 = ershov[dag[u].p1];
        int e2 = ershov[dag[u].p2];
        ershov[u] = (e1 == e2) ? (e1 + 1) : std::max(e1, e2);
        cone_sz[u] = 1 + cone_sz[dag[u].p1] + ((dag[u].p2 != dag[u].p1) ? cone_sz[dag[u].p2] : 0);
        if (cone_sz[u] > 10000) cone_sz[u] = 10000;
    }

    // Helper: simulate a topological order `order` (containing nodes n_sv..N-1) and compute
    // exact peak_live; if peak_live <= R, allocate physical 48 registers cleanly!
    auto simulate_order_no_spill = [&](const std::vector<int>& order,
                                       std::vector<Instr>& prog_out) -> int {
        std::vector<int> rem_c = init_rem_consumers;
        std::vector<int> reg_of(N, -1);
        std::array<int, 64> node_in_reg;
        node_in_reg.fill(-1);

        int live = 0;
        for (int i = 0; i < n_sv; ++i) {
            if (rem_c[i] > 0) {
                reg_of[i] = i;
                node_in_reg[i] = i;
                ++live;
            }
        }
        int peak = live;
        prog_out.clear();
        prog_out.reserve(order.size());

        for (int u : order) {
            int p1 = dag[u].p1;
            int p2 = dag[u].p2;
            int r1 = reg_of[p1];
            int r2 = reg_of[p2];

            int freed = 0;
            int dead_reg = -1;
            --rem_c[p1];
            if (rem_c[p1] == 0) {
                ++freed;
                dead_reg = r1;
            }
            if (p2 != p1) {
                --rem_c[p2];
                if (rem_c[p2] == 0) {
                    ++freed;
                    if (dead_reg == -1) dead_reg = r2;
                }
            }

            int peak_u = live + (freed == 0 ? 1 : 0);
            if (peak_u > peak) peak = peak_u;

            if (peak <= R) {
                int dst = dead_reg;
                if (dst == -1) {
                    for (int r = 0; r < R; ++r) {
                        if (node_in_reg[r] == -1) {
                            dst = r;
                            break;
                        }
                    }
                }
                if (dst == -1 || r1 < 0 || r2 < 0) {
                    peak = std::max(peak, R + 1);
                } else {
                    prog_out.push_back(Instr{dag[u].op, static_cast<uint8_t>(r1),
                                             static_cast<uint8_t>(r2), static_cast<uint8_t>(dst)});
                    if (rem_c[p1] == 0 && r1 >= 0) {
                        node_in_reg[r1] = -1;
                        reg_of[p1] = -1;
                    }
                    if (p2 != p1 && rem_c[p2] == 0 && r2 >= 0) {
                        node_in_reg[r2] = -1;
                        reg_of[p2] = -1;
                    }
                    if (rem_c[u] > 0) {
                        reg_of[u] = dst;
                        node_in_reg[dst] = u;
                    } else {
                        node_in_reg[dst] = -1;
                        reg_of[u] = -1;
                    }
                }
            }
            live = live - freed + (rem_c[u] > 0 ? 1 : 0);
        }
        return peak;
    };

    // Build a greedy priority topological order given a scoring lambda on ready nodes
    auto build_greedy_order = [&](int mode, FastRng& rng, double noise_scale) -> std::vector<int> {
        std::vector<int> indeg(N, 0);
        std::vector<int> rem_c = init_rem_consumers;
        std::vector<int> ready;
        ready.reserve(N);

        int live = 0;
        for (int i = 0; i < n_sv; ++i) {
            if (rem_c[i] > 0) ++live;
        }
        for (int u = n_sv; u < N; ++u) {
            indeg[u] = (dag[u].p1 >= n_sv ? 1 : 0) +
                       ((dag[u].p2 != dag[u].p1 && dag[u].p2 >= n_sv) ? 1 : 0);
            if (indeg[u] == 0) ready.push_back(u);
        }

        std::vector<double> rand_tie(N, 0.0);
        if (noise_scale > 0.0) {
            for (int u = n_sv; u < N; ++u) rand_tie[u] = rng.uniform01() * noise_scale;
        }

        std::vector<int> order;
        order.reserve(N - n_sv);

        while (!ready.empty()) {
            int best_pos = 0;
            double best_key = 1e30;

            for (size_t idx = 0; idx < ready.size(); ++idx) {
                int u = ready[idx];
                int p1 = dag[u].p1;
                int p2 = dag[u].p2;
                int freed = (rem_c[p1] == 1 ? 1 : 0) + ((p2 != p1 && rem_c[p2] == 1) ? 1 : 0);
                int stays = (rem_c[u] > 0 ? 1 : 0);
                int delta = stays - freed;  // -2..+1
                int peak_u = live + (freed == 0 ? 1 : 0);
                int min_prem = std::min(rem_c[p1], rem_c[p2]);
                int sum_prem = rem_c[p1] + ((p2 != p1) ? rem_c[p2] : 0);

                double key = 0.0;
                if (peak_u > R) key += 100000.0 * (peak_u - R);

                if (mode == 0) {
                    // Heuristic 1: Strict Min-Live-Delta (Sethi-Ullman / Register-Freeing First)
                    key += delta * 1000.0 + min_prem * 12.0 + sum_prem * 2.0 +
                           static_cast<double>(rem_c[u]) * 1.5 - static_cast<double>(ershov[u]) * 0.5;
                } else if (mode == 1) {
                    // Heuristic 2: Heavy-Ershov first while live is low, freeing-first when live is high
                    double pressure = (live >= R - 8) ? 2000.0 : 400.0;
                    key += delta * pressure - static_cast<double>(ershov[u]) * 45.0 +
                           min_prem * 8.0 + static_cast<double>(rem_c[u]) * 1.0;
                } else {
                    // Heuristic 3: Randomized pressure-aware tie-breaking
                    double pressure = (live >= R - 6) ? 2500.0 : 900.0;
                    key += delta * pressure + min_prem * 10.0 +
                           static_cast<double>(rem_c[u]) * 1.2 + rand_tie[u] * 120.0;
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

            int p1 = dag[u].p1;
            int p2 = dag[u].p2;
            int freed = 0;
            --rem_c[p1];
            if (rem_c[p1] == 0) ++freed;
            if (p2 != p1) {
                --rem_c[p2];
                if (rem_c[p2] == 0) ++freed;
            }
            live = live - freed + (rem_c[u] > 0 ? 1 : 0);

            for (int v : consumers[u]) {
                if (--indeg[v] == 0) ready.push_back(v);
            }
        }
        return order;
    };

    // Heuristic 2b: Target-Chain Depth-First / Subtree-Compact Order (heavy-Ershov & light-Ershov)
    auto build_dfs_order = [&](bool heavy_first) -> std::vector<int> {
        std::vector<int> roots;
        for (int u = n_sv; u < N; ++u) {
            if (init_rem_consumers[u] == 0) roots.push_back(u);
        }
        std::sort(roots.begin(), roots.end(), [&](int a, int b) {
            if (ershov[a] != ershov[b]) return heavy_first ? (ershov[a] > ershov[b]) : (ershov[a] < ershov[b]);
            return heavy_first ? (cone_sz[a] > cone_sz[b]) : (cone_sz[a] < cone_sz[b]);
        });
        std::vector<uint8_t> vis(N, 0);
        for (int i = 0; i < n_sv; ++i) vis[i] = 1;
        std::vector<int> order;
        order.reserve(N - n_sv);

        std::function<void(int)> dfs = [&](int u) {
            if (vis[u]) return;
            int p1 = dag[u].p1;
            int p2 = dag[u].p2;
            if (p1 != p2) {
                bool p1_first = heavy_first ? (ershov[p1] >= ershov[p2]) : (ershov[p1] <= ershov[p2]);
                if (p1_first) {
                    if (!vis[p1]) dfs(p1);
                    if (!vis[p2]) dfs(p2);
                } else {
                    if (!vis[p2]) dfs(p2);
                    if (!vis[p1]) dfs(p1);
                }
            } else {
                if (!vis[p1]) dfs(p1);
            }
            vis[u] = 1;
            order.push_back(u);
        };
        for (int r : roots) dfs(r);
        for (int u = n_sv; u < N; ++u) if (!vis[u]) dfs(u);
        return order;
    };

    int best_peak = INF_INT;
    std::vector<int> best_order;
    std::vector<Instr> cand_prog;

    auto try_order = [&](const std::vector<int>& ord) -> bool {
        if (static_cast<int>(ord.size()) != N - n_sv) return false;
        int pk = simulate_order_no_spill(ord, cand_prog);
        if (pk < best_peak) {
            best_peak = pk;
            best_order = ord;
        }
        if (pk <= R && verify_program_exact(p, cand_prog)) {
            out.valid = true;
            out.program = std::move(cand_prog);
            out.peak_live = pk;
            out.used_spill = false;
            return true;
        }
        return false;
    };

    FastRng rng(rng_seed ^ splitmix64(static_cast<u64>(N * 131 + p.targets.size())));
    if (try_order(build_greedy_order(0, rng, 0.0))) return out;
    if (try_order(build_dfs_order(true))) return out;
    if (try_order(build_dfs_order(false))) return out;
    if (try_order(build_greedy_order(1, rng, 0.0))) return out;
    // Also test exact chronological order (guaranteed peak_live <= live_cap+1 for live-capped DAGs!)
    {
        std::vector<int> chrono_ord;
        chrono_ord.reserve(N - n_sv);
        for (int u = n_sv; u < N; ++u) chrono_ord.push_back(u);
        if (try_order(chrono_ord)) return out;
    }

    // Up to 32 randomized tie-breaking trials if greedy exceeded R
    for (int trial = 0; trial < 32; ++trial) {
        double noise = 0.25 + 0.15 * static_cast<double>(trial % 8);
        if (try_order(build_greedy_order(2, rng, noise))) return out;
    }

    out.peak_live = best_peak;
    if (!allow_spill) return out;

    // Safe Spill / Recompute Fallback (peak_live STILL > R)
    // Emit along `best_order` dynamically, evicting cheapest-recompute / farthest-next-use
    // non-starting-value register whenever all R registers are occupied, and recomputing
    // minimal ancestor cones on demand!
    std::vector<int> order = best_order;
    if (static_cast<int>(order.size()) != N - n_sv) {
        order.clear();
        for (int u = n_sv; u < N; ++u) order.push_back(u);
    }

    // Map each node to its list of step indices in `order` where it is consumed
    std::vector<std::vector<int>> use_steps(N);
    for (int step = 0; step < static_cast<int>(order.size()); ++step) {
        int u = order[step];
        use_steps[dag[u].p1].push_back(step);
        if (dag[u].p2 != dag[u].p1) use_steps[dag[u].p2].push_back(step);
    }
    std::vector<int> use_ptr(N, 0);

    auto next_use_after = [&](int node, int cur_step) -> int {
        auto& v = use_steps[node];
        while (use_ptr[node] < static_cast<int>(v.size()) && v[use_ptr[node]] <= cur_step) {
            ++use_ptr[node];
        }
        return (use_ptr[node] < static_cast<int>(v.size())) ? v[use_ptr[node]] : INF_INT;
    };

    auto rem_uses_after = [&](int node, int cur_step) -> int {
        auto& v = use_steps[node];
        while (use_ptr[node] < static_cast<int>(v.size()) && v[use_ptr[node]] <= cur_step) {
            ++use_ptr[node];
        }
        return static_cast<int>(v.size()) - use_ptr[node];
    };

    std::vector<int> reg_of(N, -1);
    std::array<int, 64> node_in_reg;
    node_in_reg.fill(-1);
    u64 base_pinned = 0ULL;
    for (int i = 0; i < n_sv; ++i) {
        if (!use_steps[i].empty()) {
            reg_of[i] = i;
            node_in_reg[i] = i;
            base_pinned |= (1ULL << i);
        }
    }

    // Dynamic unresident recompute cost estimate (BFS capped at 12 nodes)
    std::vector<int> spill_prog_ok(1, 1);
    std::vector<Instr> spill_prog;
    spill_prog.reserve(order.size() + 64);

    auto dynamic_recompute_cost = [&](int start_nd) -> int {
        int stk[16];
        int seen[16];
        int top = 0, nseen = 0, cost = 0;
        stk[top++] = start_nd;
        while (top > 0 && cost < 12) {
            int cur = stk[--top];
            if (cur < n_sv) continue;
            bool dup = false;
            for (int k = 0; k < nseen; ++k) if (seen[k] == cur) { dup = true; break; }
            if (dup) continue;
            if (nseen < 16) seen[nseen++] = cur;
            ++cost;
            int p1 = dag[cur].p1, p2 = dag[cur].p2;
            if (reg_of[p1] < 0 && top < 16) stk[top++] = p1;
            if (p2 != p1 && reg_of[p2] < 0 && top < 16) stk[top++] = p2;
        }
        return cost;
    };

    auto pick_victim_reg = [&](u64 pinned_mask, int cur_step) -> int {
        // 1. Free register
        for (int r = 0; r < R; ++r) {
            if (node_in_reg[r] == -1 && !(pinned_mask & (1ULL << r))) return r;
        }
        // 2. Dead register (no future uses)
        for (int r = 0; r < R; ++r) {
            if (pinned_mask & (1ULL << r)) continue;
            int nd = node_in_reg[r];
            if (nd >= n_sv && next_use_after(nd, cur_step) == INF_INT) return r;
        }
        // 3. Evict live non-starting-value node with cheapest dynamic recompute cost & farthest next use
        int best_r = -1;
        double best_evict_score = 1e30;
        for (int r = 0; r < R; ++r) {
            if (pinned_mask & (1ULL << r)) continue;
            int nd = node_in_reg[r];
            if (nd < n_sv) continue;  // GOLDEN INVARIANT: never evict live starting values!
            int nu = next_use_after(nd, cur_step);
            int ru = std::max(1, rem_uses_after(nd, cur_step));
            int rc = dynamic_recompute_cost(nd);
            double sc = static_cast<double>(rc) * (1.0 + 0.35 * static_cast<double>(std::min(ru, 8))) * 1000.0 -
                        static_cast<double>(nu) * 3.0;
            if (sc < best_evict_score) {
                best_evict_score = sc;
                best_r = r;
            }
        }
        return best_r;
    };

    std::function<int(int, u64, int, int)> ensure_in_reg = [&](int u, u64 pinned_mask,
                                                               int cur_step, int depth) -> int {
        if (!spill_prog_ok[0]) return -1;
        if (reg_of[u] >= 0) return reg_of[u];
        if (u < n_sv || depth > 42 || static_cast<int>(spill_prog.size()) >= MAX_INSTRUCTIONS - 32) {
            spill_prog_ok[0] = 0;
            return -1;
        }
        int p1 = dag[u].p1;
        int p2 = dag[u].p2;
        // Materialize harder (higher ershov) parent first so fewer regs stay pinned
        int first_p = p1, second_p = p2;
        if (p1 != p2 && ershov[p2] > ershov[p1]) std::swap(first_p, second_p);

        int r_first = ensure_in_reg(first_p, pinned_mask, cur_step, depth + 1);
        if (r_first < 0) return -1;
        u64 pin2 = pinned_mask | (1ULL << r_first);

        int r_second = r_first;
        if (second_p != first_p) {
            r_second = ensure_in_reg(second_p, pin2, cur_step, depth + 1);
            if (r_second < 0) return -1;
        }
        int r1 = (first_p == p1) ? r_first : r_second;
        int r2 = (first_p == p1) ? r_second : r_first;

        // Check if either parent has NO future uses after cur_step and isn't pinned by caller
        int dst = -1;
        if (!(pinned_mask & (1ULL << r1)) && next_use_after(p1, cur_step) == INF_INT) {
            dst = r1;
        } else if (!(pinned_mask & (1ULL << r2)) && next_use_after(p2, cur_step) == INF_INT) {
            dst = r2;
        } else {
            u64 pin_both = pinned_mask | (1ULL << r1) | (1ULL << r2);
            dst = pick_victim_reg(pin_both, cur_step);
            if (dst < 0) {
                // Allow overwriting r1 or r2 if not pinned by caller (they are read BEFORE write!)
                if (!(pinned_mask & (1ULL << r1)) && p1 >= n_sv) dst = r1;
                else if (!(pinned_mask & (1ULL << r2)) && p2 >= n_sv) dst = r2;
                else dst = pick_victim_reg(pinned_mask, cur_step);
            }
        }
        if (dst < 0) {
            spill_prog_ok[0] = 0;
            return -1;
        }

        spill_prog.push_back(Instr{dag[u].op, static_cast<uint8_t>(r1),
                                   static_cast<uint8_t>(r2), static_cast<uint8_t>(dst)});

        // Evict old owner of dst
        int old_nd = node_in_reg[dst];
        if (old_nd >= 0) reg_of[old_nd] = -1;
        node_in_reg[dst] = u;
        reg_of[u] = dst;
        return dst;
    };

    for (int step = 0; step < static_cast<int>(order.size()) && spill_prog_ok[0]; ++step) {
        int u = order[step];
        // Note: if u is already in a register, it was already computed earlier!
        if (reg_of[u] >= 0) continue;
        int d = ensure_in_reg(u, base_pinned, step, 0);
        if (d < 0) break;
        // Immediately free u if it has no future uses (pure leaf target!)
        if (next_use_after(u, step) == INF_INT) {
            node_in_reg[d] = -1;
            reg_of[u] = -1;
        }
    }

    if (spill_prog_ok[0] && verify_program_exact(p, spill_prog)) {
        out.valid = true;
        out.program = std::move(spill_prog);
        out.peak_live = best_peak;
        out.used_spill = true;
    }
    return out;
}

static ScheduleResult schedule_dag_to_48(const Puzzle& p, const std::vector<DagNode>& raw_dag,
                                         u64 rng_seed = 42) {
    // 1. Try maximum-sharing deduplicated DAG without spilling first
    auto dedup = prune_and_dedup_dag(p, raw_dag);
    if (dedup.empty()) return {};
    auto r1 = schedule_pruned_dag(p, dedup, rng_seed, false);
    if (r1.valid) return r1;

    // 2. If dedup increased live width > 48, try preserving intentional re-materializations (no-dedup DCE)
    auto nodedup = prune_dag_only_dce(p, raw_dag);
    if (!nodedup.empty() && nodedup.size() != dedup.size()) {
        auto r2 = schedule_pruned_dag(p, nodedup, rng_seed ^ 0x55AA55AAULL, false);
        if (r2.valid) return r2;
    }

    // 3. Fallback to dynamic spill/recompute on dedup (and no-dedup if smaller), keeping shortest valid!
    auto s1 = schedule_pruned_dag(p, dedup, rng_seed, true);
    if (!nodedup.empty() && nodedup.size() != dedup.size()) {
        auto s2 = schedule_pruned_dag(p, nodedup, rng_seed ^ 0x55AA55AAULL, true);
        if (s2.valid && (!s1.valid || s2.program.size() < s1.program.size())) return s2;
    }
    return s1;
}

// ============================================================================
// 5. Hidden-Atom & Multi-Target Structure Extractor (extract_atoms)
// ============================================================================

struct GuidedAtom {
    i64 val = 0;
    double weight = 0.0;
    int support = 0;
    u64 mask = 0;
};

static std::vector<GuidedAtom> extract_atoms(const Puzzle& p, FactorCache& fcache) {
    std::vector<i64> targets = p.targets;
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
    const int NT = static_cast<int>(targets.size());
    if (NT < 2) return {};

    std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());
    std::unordered_map<i64, std::pair<double, u64>> atom_scores;
    atom_scores.reserve(2048);

    auto add_atom = [&](i64 v, double w, u64 mask) {
        if (v < 2 || v > p.value_limit || sv_set.count(v)) return;
        auto& entry = atom_scores[v];
        if (w > entry.first) entry.first = w;
        entry.second |= mask;
    };

    auto score_near_multiple_hub = [&](i64 H_init) {
        if (H_init < 64 || H_init > p.value_limit) return;
        // Find all targets T_k ~= m_k * H_init + e_k with |e_k| <= 2048
        std::vector<std::pair<int, i64>> hits;
        hits.reserve(NT);
        for (int k = 0; k < NT; ++k) {
            i64 T = targets[k];
            if (T + 2048 < H_init) continue;
            i64 m = (T + H_init / 2) / H_init;
            if (m < 1 || m > 4096) continue;
            i128 prod = static_cast<i128>(m) * H_init;
            i128 diff = static_cast<i128>(T) - prod;
            if (diff < 0) diff = -diff;
            if (diff <= 2048) {
                hits.push_back({k, m});
            }
        }
        if (hits.size() < 2) return;
        // Least-squares refinement: H_opt = round(sum(m_k * T_k) / sum(m_k^2))
        i128 num = 0, den = 0;
        for (auto [k, m] : hits) {
            num += static_cast<i128>(m) * targets[k];
            den += static_cast<i128>(m) * m;
        }
        if (den <= 0) return;
        i64 H_opt = static_cast<i64>((num + den / 2) / den);
        if (H_opt < 64 || H_opt > p.value_limit) return;

        // Re-evaluate hits at H_opt and check +/-32 local refinement for smooth/exact hit
        i64 best_H = H_opt;
        int best_cnt = 0;
        u64 best_mask = 0;
        i64 best_err_sum = std::numeric_limits<i64>::max();

        auto eval_H = [&](i64 Hc, int& cnt_out, u64& mask_out, i64& err_out) {
            cnt_out = 0;
            mask_out = 0;
            err_out = 0;
            for (int k = 0; k < NT; ++k) {
                i64 T = targets[k];
                if (T + 2048 < Hc) continue;
                i64 m = (T + Hc / 2) / Hc;
                if (m < 1 || m > 4096) continue;
                i128 diff = static_cast<i128>(T) - static_cast<i128>(m) * Hc;
                if (diff < 0) diff = -diff;
                if (diff <= 2048) {
                    ++cnt_out;
                    if (k < 64) mask_out |= (1ULL << k);
                    err_out += static_cast<i64>(diff);
                }
            }
        };

        eval_H(H_opt, best_cnt, best_mask, best_err_sum);
        if (best_cnt < 2) return;

        // Try local shifts around H_opt to snap to exact factor/smooth hub if present
        int best_smooth_bonus = 0;
        for (int s = -24; s <= 24; ++s) {
            i64 Hc = H_opt + s;
            if (Hc < 64 || Hc > p.value_limit) continue;
            int cnt = 0;
            u64 msk = 0;
            i64 esum = 0;
            eval_H(Hc, cnt, msk, esum);
            if (cnt < best_cnt) continue;
            // Quick smoothness check with small primes
            i64 tmp = Hc;
            int smooth_hits = 0;
            for (int sp : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31}) {
                while (tmp % sp == 0) {
                    tmp /= sp;
                    ++smooth_hits;
                }
            }
            if (cnt > best_cnt || (cnt == best_cnt && (smooth_hits > best_smooth_bonus + 2 ||
                (smooth_hits >= best_smooth_bonus && esum < best_err_sum)))) {
                best_cnt = cnt;
                best_mask = msk;
                best_err_sum = esum;
                best_H = Hc;
                best_smooth_bonus = smooth_hits;
            }
        }

        if (best_cnt >= 3 || (best_cnt == 2 && best_H >= 4096)) {
            double w = static_cast<double>(best_cnt - 1) * static_cast<double>(bitlen64(best_H)) * 1.4;
            if (best_cnt >= 4) w *= 1.5;
            add_atom(best_H, w, best_mask);
        }
    };

    // 1. Tight target clusters (|T_j - T_i| <= 4096) & Near-multiple / rational ratios
    std::vector<i64> hub_candidates;
    hub_candidates.reserve(256);

    for (int i = 0; i < NT; ++i) {
        if (i + 1 < NT && targets[i + 1] - targets[i] <= 4096) {
            hub_candidates.push_back((targets[i] + targets[i + 1]) / 2);
        }
        for (int j = i + 1; j < NT; ++j) {
            i64 ti = targets[i], tj = targets[j];
            // Pairwise exact GCD
            i64 g = fast_gcd(ti, tj);
            if (g >= 64) {
                hub_candidates.push_back(g);
            }
            // Near-multiple q = round(tj / ti)
            if (ti >= 64) {
                i64 q = (tj + ti / 2) / ti;
                if (q >= 1 && q <= 128) {
                    i128 diff = static_cast<i128>(tj) - static_cast<i128>(q) * ti;
                    if (diff < 0) diff = -diff;
                    if (diff <= static_cast<i128>(2048) * (q + 1)) {
                        hub_candidates.push_back((tj + q / 2) / q);
                    }
                }
                // Small rational ratio p/q (2 <= q <= 24): T_i ~= p*H, T_j ~= q*H
                for (i64 q2 = 2; q2 <= 24; ++q2) {
                    i64 p2 = static_cast<i64>((static_cast<i128>(q2) * ti + tj / 2) / tj);
                    if (p2 < 1 || p2 >= q2) continue;
                    if (fast_gcd(p2, q2) != 1) continue;
                    i128 diff = static_cast<i128>(q2) * ti - static_cast<i128>(p2) * tj;
                    if (diff < 0) diff = -diff;
                    if (diff <= static_cast<i128>(2048) * (p2 + q2)) {
                        hub_candidates.push_back((tj + q2 / 2) / q2);
                        break;
                    }
                }
            }
        }
    }

    // 2. Difference-GCD (|T_j - T_i| = d * H)
    std::vector<std::tuple<i64, int, int>> diffs;
    diffs.reserve(NT * 4);
    for (int i = 0; i < NT; ++i) {
        for (int j = i + 1; j < std::min(NT, i + 6); ++j) {
            i64 d = targets[j] - targets[i];
            if (d >= 64) diffs.push_back({d, i, j});
        }
    }
    std::unordered_map<i64, u64> diff_gcd_mask;
    const int ND = std::min<int>(static_cast<int>(diffs.size()), 120);
    for (int a = 0; a < ND; ++a) {
        i64 da = std::get<0>(diffs[a]);
        for (int b = a + 1; b < ND; ++b) {
            i64 g = fast_gcd(da, std::get<0>(diffs[b]));
            if (g >= 64 && g <= p.value_limit) {
                int ia = std::get<1>(diffs[a]), ja = std::get<2>(diffs[a]);
                int ib = std::get<1>(diffs[b]), jb = std::get<2>(diffs[b]);
                u64 m = 0;
                if (ia < 64) m |= (1ULL << ia);
                if (ja < 64) m |= (1ULL << ja);
                if (ib < 64) m |= (1ULL << ib);
                if (jb < 64) m |= (1ULL << jb);
                diff_gcd_mask[g] |= m;
            }
        }
    }
    for (const auto& [H, msk] : diff_gcd_mask) {
        // Count exact affine cluster size mod H
        std::unordered_map<i64, std::pair<int, u64>> rem_groups;
        for (int k = 0; k < NT; ++k) {
            i64 r = targets[k] % H;
            auto& g = rem_groups[r];
            ++g.first;
            if (k < 64) g.second |= (1ULL << k);
        }
        for (const auto& [r, info] : rem_groups) {
            if (info.first >= 3) {
                double w = static_cast<double>(info.first - 1) * static_cast<double>(bitlen64(H)) * 1.3;
                add_atom(H, w, info.second);
                if (r >= 64) add_atom(r, w * 0.7, info.second);
            }
        }
    }

    // Deduplicate hub_candidates roughly (within 128) and score each
    std::sort(hub_candidates.begin(), hub_candidates.end());
    std::vector<i64> unique_hubs;
    for (i64 h : hub_candidates) {
        if (unique_hubs.empty() || h - unique_hubs.back() > 128) {
            unique_hubs.push_back(h);
        }
    }
    if (unique_hubs.size() > 96) unique_hubs.resize(96);
    for (i64 h : unique_hubs) score_near_multiple_hub(h);

    // 3. Hidden Bilinear Atoms m * a_i * a_j + e:
    //    (a) Exact target factors + +/-128 shifted factors via fast segmented sieve (primes <= 4096)
    //        over +/-640 window to catch large-e smooth/factored targets too!
    //    (b) Factors of our top discovered near-multiple hubs H +/- 32 (catches |e| up to 2048!)
    std::unordered_map<i64, u64> factor_support;
    factor_support.reserve(4096);

    auto record_factors_for_mask = [&](u64 val, u64 mask, bool add_pairs) {
        const auto& pf = fcache.factor(val, 180);
        // Collect unique primes and small powers
        std::vector<i64> atoms;
        atoms.reserve(pf.size() + 8);
        for (size_t i = 0; i < pf.size();) {
            size_t j = i;
            while (j < pf.size() && pf[j] == pf[i]) ++j;
            u64 pr = pf[i];
            int mult = static_cast<int>(j - i);
            if (pr >= 5 && pr <= static_cast<u64>(p.value_limit)) {
                atoms.push_back(static_cast<i64>(pr));
            }
            if (mult >= 2 && pr >= 3) {
                u128 sq = static_cast<u128>(pr) * pr;
                if (sq <= static_cast<u128>(p.value_limit)) atoms.push_back(static_cast<i64>(sq));
            }
            if (mult >= 3 && pr >= 2 && pr <= 64) {
                u128 cb = static_cast<u128>(pr) * pr * pr;
                if (cb <= static_cast<u128>(p.value_limit)) atoms.push_back(static_cast<i64>(cb));
            }
            i = j;
        }
        std::sort(atoms.begin(), atoms.end());
        atoms.erase(std::unique(atoms.begin(), atoms.end()), atoms.end());
        for (i64 a : atoms) factor_support[a] |= mask;
        if (add_pairs) {
            const int lim = std::min<int>(static_cast<int>(atoms.size()), 8);
            for (int a = 0; a < lim; ++a) {
                for (int b = a + 1; b < lim; ++b) {
                    i128 prod = static_cast<i128>(atoms[a]) * atoms[b];
                    if (prod >= 35 && prod <= static_cast<i128>(p.value_limit)) {
                        factor_support[static_cast<i64>(prod)] |= mask;
                    }
                }
            }
        }
    };

    const auto& sp4096 = small_primes_4096();
    static constexpr int SIEVE_RAD = 640;
    std::vector<u64> sieve_rem(2 * SIEVE_RAD + 1);

    for (int k = 0; k < NT; ++k) {
        u64 tmask = (k < 64) ? (1ULL << k) : 0ULL;
        i64 T = targets[k];
        // Exact target factorization
        record_factors_for_mask(static_cast<u64>(T), tmask, true);

        // Fast segmented sieve on [T - SIEVE_RAD, T + SIEVE_RAD] with primes <= 4096
        i64 lo = std::max<i64>(2, T - SIEVE_RAD);
        i64 hi = std::min<i64>(p.value_limit, T + SIEVE_RAD);
        int len = static_cast<int>(hi - lo + 1);
        for (int i = 0; i < len; ++i) sieve_rem[i] = static_cast<u64>(lo + i);
        for (int pr : sp4096) {
            i64 first = ((lo + pr - 1) / pr) * pr;
            for (i64 x = first; x <= hi; x += pr) {
                u64& v = sieve_rem[static_cast<size_t>(x - lo)];
                while (v % static_cast<u64>(pr) == 0) v /= static_cast<u64>(pr);
            }
        }
        // Pick the top 3 smoothest shifts (smallest remaining cofactor; prefer |e| <= 128 first,
        // then up to +/-640 if cofactor is tiny <= 1024!)
        std::vector<std::pair<u64, i64>> smooth_shifts;
        smooth_shifts.reserve(16);
        for (int i = 0; i < len; ++i) {
            i64 x = lo + i;
            if (x == T) continue;
            i64 abse = std::abs(x - T);
            u64 cof = sieve_rem[i];
            if (cof == 1 || (abse <= 128 && cof <= 100000ULL) || (abse <= 640 && cof <= 4096ULL)) {
                u64 rank = cof * 16ULL + static_cast<u64>(abse / 32);
                smooth_shifts.push_back({rank, x});
            }
        }
        std::sort(smooth_shifts.begin(), smooth_shifts.end());
        int take = std::min<int>(static_cast<int>(smooth_shifts.size()), 3);
        for (int s = 0; s < take; ++s) {
            record_factors_for_mask(static_cast<u64>(smooth_shifts[s].second), tmask, true);
        }
    }

    // Also factor top discovered hubs (and nearby +/-16) so hidden factors a_i, a_j of large-e hubs surface!
    std::vector<std::tuple<double, i64, u64>> cur_hubs;
    cur_hubs.reserve(atom_scores.size());
    for (const auto& [v, pr] : atom_scores) cur_hubs.push_back({pr.first, v, pr.second});
    std::sort(cur_hubs.begin(), cur_hubs.end(), std::greater<>());
    int n_hub_fac = std::min<int>(static_cast<int>(cur_hubs.size()), 12);
    for (int i = 0; i < n_hub_fac; ++i) {
        i64 hv = std::get<1>(cur_hubs[i]);
        u64 hm = std::get<2>(cur_hubs[i]);
        record_factors_for_mask(static_cast<u64>(hv), hm, true);
    }

    for (const auto& [atom, msk] : factor_support) {
        int sup = __builtin_popcountll(msk);
        if (sup >= 3) {
            double w = static_cast<double>(sup - 1) * static_cast<double>(bitlen64(atom)) * 1.1;
            add_atom(atom, w, msk);
        }
    }

    // Collect and pick top 20 high-value guided atoms
    std::vector<GuidedAtom> result;
    result.reserve(atom_scores.size());
    for (const auto& [v, pr] : atom_scores) {
        int sup = __builtin_popcountll(pr.second);
        if (sup < 2) continue;
        result.push_back(GuidedAtom{v, pr.first, sup, pr.second});
    }
    std::sort(result.begin(), result.end(), [](const GuidedAtom& a, const GuidedAtom& b) {
        if (a.weight != b.weight) return a.weight > b.weight;
        return a.val < b.val;
    });
    if (result.size() > 20) result.resize(20);
    return result;
}

// ============================================================================
// 6. Compact R1 Table + Remaining-Targets Cost Estimator + V-Wide Mini-Search
// ============================================================================

struct R1Entry {
    i64 val = 0;
    uint16_t p1 = 0;
    uint16_t p2 = 0;
    uint8_t op = 0;
};

struct R1HashTable {
    static constexpr size_t SIZE = 65536;
    static constexpr size_t MASK = SIZE - 1;

    struct Slot {
        i64 val = 0;
        uint32_t epoch = 0;
        uint16_t p1 = 0;
        uint16_t p2 = 0;
        uint8_t op = 0;
    };

    std::vector<Slot> slots;
    std::vector<i64> sorted_vals;
    uint32_t cur_epoch = 1;

    R1HashTable() : slots(SIZE) {}

    void reset() {
        ++cur_epoch;
        if (cur_epoch == 0) {
            for (auto& s : slots) s.epoch = 0;
            cur_epoch = 1;
        }
        sorted_vals.clear();
    }

    inline bool insert(i64 val, uint16_t p1, uint16_t p2, uint8_t op) {
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(val))) & MASK;
        for (size_t probe = 0; probe < 12; ++probe) {
            Slot& s = slots[(idx + probe) & MASK];
            if (s.epoch != cur_epoch) {
                s.epoch = cur_epoch;
                s.val = val;
                s.p1 = p1;
                s.p2 = p2;
                s.op = op;
                sorted_vals.push_back(val);
                return true;
            }
            if (s.val == val) return false;
        }
        return false;
    }

    inline bool find(i64 val, R1Entry& out) const {
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(val))) & MASK;
        for (size_t probe = 0; probe < 12; ++probe) {
            const Slot& s = slots[(idx + probe) & MASK];
            if (s.epoch != cur_epoch) return false;
            if (s.val == val) {
                out = R1Entry{s.val, s.p1, s.p2, s.op};
                return true;
            }
        }
        return false;
    }

    inline bool contains(i64 val) const {
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(val))) & MASK;
        for (size_t probe = 0; probe < 12; ++probe) {
            const Slot& s = slots[(idx + probe) & MASK];
            if (s.epoch != cur_epoch) return false;
            if (s.val == val) return true;
        }
        return false;
    }
};

struct BeamState {
    std::vector<DagNode> dag;
    std::vector<uint16_t> active_nodes;
    std::vector<i64> sorted_vals;
    std::unordered_map<i64, uint16_t> val_to_node;
    u64 covered_mask = 0;
    u64 val_set_hash = 0;
    int est_live = 0;
    double rem_cost_sum = 0.0;
    double score = 0.0;

    inline bool has_val(i64 v) const { return val_to_node.find(v) != val_to_node.end(); }

    inline void retire_one_active(int n_sv, const std::vector<i64>& targets,
                                  const std::vector<GuidedAtom>& atoms,
                                  const std::vector<i64>* pin_vals = nullptr) {
        if (static_cast<int>(active_nodes.size()) <= n_sv + 2) return;
        std::array<int, 64> bocc{};
        for (uint16_t id : active_nodes) {
            int b = bitlen64(static_cast<i64>(dag[id].val));
            if (b < 64) ++bocc[b];
        }
        const int NT = static_cast<int>(targets.size());
        const u64 all_m = (NT >= 64) ? ~0ULL : ((1ULL << NT) - 1ULL);
        const u64 uncov_m = all_m & ~covered_mask;
        const int cur_sz = static_cast<int>(dag.size());

        int best_pos = -1;
        double worst_util = 1e30;

        for (size_t pos = 0; pos < active_nodes.size(); ++pos) {
            uint16_t id = active_nodes[pos];
            if (static_cast<int>(id) < n_sv) continue;  // Keep starting values active
            i64 v = static_cast<i64>(dag[id].val);
            if (pin_vals) {
                bool pinned = false;
                for (i64 pv : *pin_vals) if (pv == v) { pinned = true; break; }
                if (pinned) continue;
            }
            double util = 0.0;
            bool is_target = std::binary_search(targets.begin(), targets.end(), v);
            int b = bitlen64(v);

            // Strongly keep high-density small & medium anchors (fuel for M-in-R1 & R1*R1 jumps!)
            if (v == 1 || v == 2) util += 90.0;
            else if (v <= 64) util += 42.0;
            else if (v <= 4096) util += 32.0;
            else if (v <= (1LL << 22)) util += 22.0;
            else if (v <= (1LL << 30)) util += 12.0;

            if (b < 64 && bocc[b] <= 1) util += 22.0;
            else if (b < 64 && bocc[b] == 2) util += 10.0;
            else if (b < 64 && bocc[b] >= 5) util -= 6.0;

            // Keep guided atoms with remaining uncovered targets
            for (const auto& ga : atoms) {
                if (ga.val == v && __builtin_popcountll(ga.mask & uncov_m) >= 2) {
                    util += 55.0;
                    break;
                }
            }

            // Proximity / multiple bonus to uncovered targets
            bool near_uncov = false;
            for (int k = 0; k < NT; ++k) {
                if (k < 64 && (covered_mask & (1ULL << k))) continue;
                i64 T = targets[k];
                i64 diff = (T > v) ? (T - v) : (v - T);
                if (diff <= std::max<i64>(4096, T / 24)) {
                    util += 30.0;
                    near_uncov = true;
                    break;
                }
            }

            // Immediately retire large already-covered leaf targets not near any remaining target!
            if (is_target && !near_uncov && v > (1LL << 24)) {
                util -= 35.0;
            } else if (!is_target && cur_sz - static_cast<int>(id) <= 4) {
                util += 10.0;
            }

            // Prefer retiring older redundant nodes on ties
            util += static_cast<double>(id) * 0.005;
            if (util < worst_util) {
                worst_util = util;
                best_pos = static_cast<int>(pos);
            }
        }
        if (best_pos < 0) return;

        uint16_t vic_id = active_nodes[best_pos];
        i64 vic_v = static_cast<i64>(dag[vic_id].val);
        active_nodes[best_pos] = active_nodes.back();
        active_nodes.pop_back();
        val_to_node.erase(vic_v);
        auto it = std::lower_bound(sorted_vals.begin(), sorted_vals.end(), vic_v);
        if (it != sorted_vals.end() && *it == vic_v) sorted_vals.erase(it);
    }

    inline uint16_t add_node(i64 v, uint16_t p1, uint16_t p2, uint8_t op,
                             const std::vector<i64>& targets, int live_cap = 0, int n_sv = 0,
                             const std::vector<GuidedAtom>* atoms = nullptr,
                             const std::vector<i64>* pin_vals = nullptr) {
        auto it = val_to_node.find(v);
        if (it != val_to_node.end()) return it->second;

        auto tit = std::lower_bound(targets.begin(), targets.end(), v);
        bool is_target = (tit != targets.end() && *tit == v);

        // In live-capped mode, if v is a large leaf target not near any remaining uncovered target
        // and not pinned for a chain step, emit it into `dag` directly WITHOUT evicting a live anchor!
        bool skip_active = false;
        if (live_cap > 0 && static_cast<int>(active_nodes.size()) >= live_cap &&
            is_target && v > (1LL << 24)) {
            bool pinned = false;
            if (pin_vals) {
                for (i64 pv : *pin_vals) if (pv == v) { pinned = true; break; }
            }
            if (!pinned) {
                bool near_uncov = false;
                const int NT = static_cast<int>(targets.size());
                for (int k = 0; k < NT; ++k) {
                    if (targets[k] == v) continue;
                    if (k < 64 && (covered_mask & (1ULL << k))) continue;
                    i64 T = targets[k];
                    i64 diff = (T > v) ? (T - v) : (v - T);
                    if (diff <= std::max<i64>(4096, T / 24)) {
                        near_uncov = true;
                        break;
                    }
                }
                if (!near_uncov) skip_active = true;
            }
        }

        if (!skip_active && live_cap > 0 && static_cast<int>(active_nodes.size()) >= live_cap &&
            atoms != nullptr) {
            retire_one_active(n_sv, targets, *atoms, pin_vals);
        }
        uint16_t nid = static_cast<uint16_t>(dag.size());
        dag.push_back(DagNode{static_cast<uint64_t>(v), p1, p2, op});
        if (!skip_active) {
            active_nodes.push_back(nid);
            val_to_node.emplace(v, nid);
            val_set_hash ^= splitmix64(static_cast<u64>(v));
            auto pos = std::lower_bound(sorted_vals.begin(), sorted_vals.end(), v);
            sorted_vals.insert(pos, v);
        }
        if (is_target) {
            size_t tidx = static_cast<size_t>(tit - targets.begin());
            if (tidx < 64) covered_mask |= (1ULL << tidx);
        }
        return nid;
    }
};

static void build_r1_for_state(const BeamState& st, i64 vl, R1HashTable& r1) {
    r1.reset();
    const int N = static_cast<int>(st.active_nodes.size());

    // Select active subset of indices if |active| > 104 so R1 stays fast & compact (<= ~36k entries)
    std::vector<uint16_t> active;
    if (N <= 104) {
        active = st.active_nodes;
    } else {
        std::vector<uint8_t> chosen(N, 0);
        for (int i = 0; i < std::min(N, 18); ++i) chosen[i] = 1;
        for (int i = std::max(0, N - 36); i < N; ++i) chosen[i] = 1;
        int small_cnt = 0;
        std::array<int, 64> bucket_cnt{};
        for (int i = 0; i < N; ++i) {
            i64 v = static_cast<i64>(st.dag[st.active_nodes[i]].val);
            if (v <= 4096 && small_cnt < 26) {
                if (!chosen[i]) {
                    chosen[i] = 1;
                    ++small_cnt;
                }
            }
            int b = bitlen64(v);
            if (b < 64 && bucket_cnt[b] < 2) {
                if (!chosen[i]) {
                    chosen[i] = 1;
                    ++bucket_cnt[b];
                }
            }
        }
        for (int i = 0; i < N && static_cast<int>(active.size()) < 108; ++i) {
            if (chosen[i]) active.push_back(st.active_nodes[i]);
        }
    }

    const size_t M = active.size();
    for (size_t a = 0; a < M; ++a) {
        uint16_t ia = active[a];
        i64 va = static_cast<i64>(st.dag[ia].val);
        // Self-ops: va + va, va * va, va / va = 1
        i64 out = 0;
        if (eval_op_safe(OP_ADD, va, va, vl, out) && !st.has_val(out)) r1.insert(out, ia, ia, OP_ADD);
        if (eval_op_safe(OP_MUL, va, va, vl, out) && !st.has_val(out)) r1.insert(out, ia, ia, OP_MUL);
        if (!st.has_val(1)) r1.insert(1, ia, ia, OP_DIV);

        for (size_t b = a + 1; b < M; ++b) {
            uint16_t ib = active[b];
            i64 vb = static_cast<i64>(st.dag[ib].val);
            if (r1.sorted_vals.size() >= 36000) break;

            if (eval_op_safe(OP_ADD, va, vb, vl, out) && !st.has_val(out)) {
                r1.insert(out, ia, ib, OP_ADD);
            }
            if (va > vb) {
                if (eval_op_safe(OP_SUB, va, vb, vl, out) && !st.has_val(out))
                    r1.insert(out, ia, ib, OP_SUB);
                if (vb > 1 && (va % vb) == 0 && !st.has_val(va / vb))
                    r1.insert(va / vb, ia, ib, OP_DIV);
            } else if (vb > va) {
                if (eval_op_safe(OP_SUB, vb, va, vl, out) && !st.has_val(out))
                    r1.insert(out, ib, ia, OP_SUB);
                if (va > 1 && (vb % va) == 0 && !st.has_val(vb / va))
                    r1.insert(vb / va, ib, ia, OP_DIV);
            }
            if (va > 1 && vb > 1 && eval_op_safe(OP_MUL, va, vb, vl, out) && !st.has_val(out)) {
                r1.insert(out, ia, ib, OP_MUL);
            }
        }
        if (r1.sorted_vals.size() >= 36000) break;
    }
    std::sort(r1.sorted_vals.begin(), r1.sorted_vals.end());
}

struct TwoOpRecipe {
    bool found = false;
    R1Entry r1_step;  // first op producing u in R1
    uint16_t v_node = 0;  // second operand in V (or 0xFFFF for self-op u op u)
    uint8_t op2 = 0;
    bool u_is_left = true;  // true: u op2 v; false: v op2 u
};

static TwoOpRecipe check_r2_quick(i64 T, const BeamState& st, const R1HashTable& r1, i64 vl) {
    TwoOpRecipe rec;
    R1Entry e;
    // Self-ops on R1: 2*u = T or u*u = T
    if ((T & 1LL) == 0 && r1.find(T / 2, e)) {
        rec.found = true;
        rec.r1_step = e;
        rec.v_node = 0xFFFF;
        rec.op2 = OP_ADD;
        return rec;
    }
    i64 sq = exact_isqrt(T);
    if (sq > 1 && static_cast<i128>(sq) * sq == T && r1.find(sq, e)) {
        rec.found = true;
        rec.r1_step = e;
        rec.v_node = 0xFFFF;
        rec.op2 = OP_MUL;
        return rec;
    }

    // Iterate over active V
    for (uint16_t vi : st.active_nodes) {
        i64 v = static_cast<i64>(st.dag[vi].val);
        // u + v = T -> u = T - v
        if (T > v && r1.find(T - v, e)) {
            return TwoOpRecipe{true, e, vi, OP_ADD, true};
        }
        // u - v = T -> u = T + v <= vl
        if (static_cast<i128>(T) + v <= vl && r1.find(T + v, e)) {
            return TwoOpRecipe{true, e, vi, OP_SUB, true};
        }
        // v - u = T -> u = v - T
        if (v > T && r1.find(v - T, e)) {
            return TwoOpRecipe{true, e, vi, OP_SUB, false};
        }
        // u * v = T -> u = T / v
        if (v > 1 && (T % v) == 0 && r1.find(T / v, e)) {
            return TwoOpRecipe{true, e, vi, OP_MUL, true};
        }
        // u / v = T -> u = T * v <= vl
        if (v > 1 && static_cast<i128>(T) * v <= vl && r1.find(T * v, e)) {
            return TwoOpRecipe{true, e, vi, OP_DIV, true};
        }
        // v / u = T -> u = v / T
        if (v > T && (v % T) == 0 && r1.find(v / T, e)) {
            return TwoOpRecipe{true, e, vi, OP_DIV, false};
        }
    }
    return rec;
}

static inline double approx_delta_cost(i64 d, const BeamState& st, const R1HashTable& r1) {
    if (d <= 0) return 0.0;
    if (st.has_val(d)) return 0.0;
    if (r1.contains(d)) return 1.0;
    if (d <= 32) return 2.0;
    return std::max(2.0, static_cast<double>(bitlen64(d)) / 5.4);
}

static double est_rem_cost(i64 T, const BeamState& st, const R1HashTable& r1, i64 vl,
                           uint16_t* best_ref_node = nullptr) {
    if (st.has_val(T)) {
        if (best_ref_node) *best_ref_node = st.val_to_node.at(T);
        return 0.0;
    }
    if (r1.contains(T)) return 1.0;
    if (check_r2_quick(T, st, r1, vl).found) return 2.0;

    double best = std::max(3.0, static_cast<double>(bitlen64(T)) / 6.0);

    // (a) Direct distance to closest values in sorted V
    const auto& sv = st.sorted_vals;
    if (!sv.empty()) {
        auto it = std::lower_bound(sv.begin(), sv.end(), T);
        if (it != sv.end()) {
            i64 diff = *it - T;
            double c = 1.0 + approx_delta_cost(diff, st, r1);
            if (c < best) {
                best = c;
                if (best_ref_node) *best_ref_node = st.val_to_node.at(*it);
            }
        }
        if (it != sv.begin()) {
            --it;
            i64 diff = T - *it;
            double c = 1.0 + approx_delta_cost(diff, st, r1);
            if (c < best) {
                best = c;
                if (best_ref_node) *best_ref_node = st.val_to_node.at(*it);
            }
        }
    }

    // (a2) Direct distance to closest values in sorted R1
    const auto& r1s = r1.sorted_vals;
    if (!r1s.empty()) {
        auto it = std::lower_bound(r1s.begin(), r1s.end(), T);
        if (it != r1s.end()) {
            double c = 2.0 + approx_delta_cost(*it - T, st, r1);
            if (c < best) best = c;
        }
        if (it != r1s.begin()) {
            --it;
            double c = 2.0 + approx_delta_cost(T - *it, st, r1);
            if (c < best) best = c;
        }
    }

    // (b) Near-multiple / exact-ratio to active V: u in V, u < T
    for (uint16_t idx : st.active_nodes) {
        i64 u = static_cast<i64>(st.dag[idx].val);
        if (u < 2) continue;
        if (u < T) {
            i64 q = (T + u / 2) / u;
            if (q >= 2) {
                i128 prod = static_cast<i128>(q) * u;
                if (prod <= vl) {
                    i64 rem = static_cast<i64>(prod > T ? (prod - T) : (T - prod));
                    double cq = approx_delta_cost(q, st, r1);
                    double cr = (rem == 0) ? 0.0 : (1.0 + approx_delta_cost(rem, st, r1));
                    double c = cq + 1.0 + cr;
                    if (c < best) {
                        best = c;
                        if (best_ref_node) *best_ref_node = idx;
                    }
                }
            }
        } else if (u > T && (u / T) <= 256) {
            i64 d = (u + T / 2) / T;
            if (d >= 2) {
                i128 prod = static_cast<i128>(d) * T;
                i64 rem = static_cast<i64>(prod > u ? (prod - u) : (u - prod));
                if (rem == 0) {
                    double c = approx_delta_cost(d, st, r1) + 1.0;
                    if (c < best) {
                        best = c;
                        if (best_ref_node) *best_ref_node = idx;
                    }
                } else if (rem <= u / 4) {
                    double c = approx_delta_cost(d, st, r1) + 2.0 + approx_delta_cost(rem, st, r1);
                    if (c < best) {
                        best = c;
                        if (best_ref_node) *best_ref_node = idx;
                    }
                }
            }
        }
    }
    return best;
}

// Fast incremental register-pressure estimate for a partial DAG
static int estimate_partial_live(const BeamState& st, int n_sv,
                                 const std::vector<uint8_t>& needed_future) {
    const int N = static_cast<int>(st.dag.size());
    std::vector<int> rem(N, 0);
    for (int u = 0; u < N; ++u) {
        if (u < static_cast<int>(needed_future.size()) && needed_future[u]) rem[u] += 1;
    }
    for (int u = n_sv; u < N; ++u) {
        ++rem[st.dag[u].p1];
        if (st.dag[u].p2 != st.dag[u].p1) ++rem[st.dag[u].p2];
    }
    int live = 0;
    for (int i = 0; i < n_sv; ++i) if (rem[i] > 0) ++live;
    int peak = live;
    for (int u = n_sv; u < N; ++u) {
        int p1 = st.dag[u].p1, p2 = st.dag[u].p2;
        int freed = 0;
        if (--rem[p1] == 0) ++freed;
        if (p2 != p1 && --rem[p2] == 0) ++freed;
        int pk_u = live + (freed == 0 ? 1 : 0);
        if (pk_u > peak) peak = pk_u;
        live = live - freed + (rem[u] > 0 ? 1 : 0);
    }
    return peak;
}

static void evaluate_state(BeamState& st, const Puzzle& p, const std::vector<i64>& targets,
                           const R1HashTable& r1, double alpha,
                           const std::vector<GuidedAtom>& atoms, bool use_atoms,
                           std::vector<double>& per_target_cost) {
    const int NT = static_cast<int>(targets.size());
    per_target_cost.assign(NT, 0.0);
    std::vector<uint8_t> future_ref(st.dag.size(), 0);
    double sum = 0.0;
    for (int k = 0; k < NT; ++k) {
        if (k < 64 && (st.covered_mask & (1ULL << k))) continue;
        uint16_t ref = 0xFFFF;
        double c = est_rem_cost(targets[k], st, r1, p.value_limit, &ref);
        per_target_cost[k] = c;
        sum += c;
        if (ref < st.dag.size()) future_ref[ref] = 1;
    }
    st.rem_cost_sum = sum;
    st.est_live = estimate_partial_live(st, static_cast<int>(p.starting_values.size()), future_ref);

    double live_pen = 0.0;
    if (st.est_live > 44) live_pen += 0.6 * static_cast<double>(st.est_live - 44);
    if (st.est_live > 47) live_pen += 2.0 * static_cast<double>(st.est_live - 47);

    // Small bonus for already holding high-support guided atoms that still have uncovered targets
    double atom_bonus = 0.0;
    if (use_atoms) {
        u64 uncov_mask = ((NT >= 64) ? ~0ULL : ((1ULL << NT) - 1ULL)) & ~st.covered_mask;
        for (const auto& ga : atoms) {
            if (st.has_val(ga.val)) {
                int rem_sup = __builtin_popcountll(ga.mask & uncov_mask);
                if (rem_sup >= 2) atom_bonus += 0.35 * static_cast<double>(rem_sup);
            }
        }
    }

    st.score = static_cast<double>(st.dag.size() - p.starting_values.size()) +
               alpha * st.rem_cost_sum + live_pen - atom_bonus;
}

// ============================================================================
// 7. V-Wide Single-Target Short Chain Mini-Search (NO 45-reg cap!)
// ============================================================================

struct ChainStep {
    i64 val;
    i64 p1_val;
    i64 p2_val;
    uint8_t op;
};

static bool apply_chain_to_state(BeamState& st, const std::vector<ChainStep>& chain,
                                 const std::vector<i64>& targets, i64 vl, size_t max_steps,
                                 int live_cap = 0, int n_sv = 0,
                                 const std::vector<GuidedAtom>* atoms = nullptr) {
    size_t lim = std::min(chain.size(), max_steps);
    std::vector<i64> pins;
    for (size_t i = 0; i < lim; ++i) {
        const auto& cs = chain[i];
        if (st.has_val(cs.val)) continue;
        auto it1 = st.val_to_node.find(cs.p1_val);
        auto it2 = st.val_to_node.find(cs.p2_val);
        if (it1 == st.val_to_node.end() || it2 == st.val_to_node.end()) return false;
        i64 chk = 0;
        if (!eval_op_safe(cs.op, cs.p1_val, cs.p2_val, vl, chk) || chk != cs.val) return false;
        uint16_t n1 = it1->second, n2 = it2->second;
        if (live_cap > 0) {
            pins.clear();
            pins.push_back(cs.p1_val);
            pins.push_back(cs.p2_val);
            for (size_t j = i + 1; j < lim; ++j) {
                pins.push_back(chain[j].p1_val);
                pins.push_back(chain[j].p2_val);
            }
            st.add_node(cs.val, n1, n2, cs.op, targets, live_cap, n_sv, atoms, &pins);
        } else {
            st.add_node(cs.val, n1, n2, cs.op, targets);
        }
    }
    return true;
}

// Guaranteed fallback chain relative to active V (adaptive radix-16/binary Horner to T)
static std::vector<ChainStep> build_fallback_chain_for_val(i64 T, const BeamState& st, i64 vl) {
    std::vector<ChainStep> out;
    if (st.has_val(T)) return out;
    std::unordered_set<i64> have;
    have.reserve(st.active_nodes.size() * 2 + 64);
    for (uint16_t id : st.active_nodes) have.insert(static_cast<i64>(st.dag[id].val));

    auto push = [&](i64 a, i64 b, uint8_t op) -> i64 {
        i64 r = 0;
        if (!eval_op_safe(op, a, b, vl, r)) return -1;
        if (!have.count(r)) {
            out.push_back(ChainStep{r, a, b, op});
            have.insert(r);
        }
        return r;
    };

    if (!have.count(1)) {
        i64 s0 = static_cast<i64>(st.dag[0].val);
        push(s0, s0, OP_DIV);
    }
    if (T == 1) return out;
    if (!have.count(2)) push(1, 1, OP_ADD);
    if (T == 2) return out;

    // Pick largest radix B = 2^k (k in {4, 3, 2, 1}) where all needed digits are cheap
    // For T >= 1024, radix-16 with on-demand digits 1..15 uses ~bitlen/2 ops instead of ~1.5*bitlen!
    if (T >= 1024 && vl >= 16) {
        if (!have.count(4)) push(2, 2, OP_ADD);
        if (!have.count(8)) push(4, 4, OP_ADD);
        if (!have.count(16)) push(8, 8, OP_ADD);

        auto ensure_digit = [&](i64 d) -> bool {
            if (d <= 0 || have.count(d)) return true;
            // Build d in 1..15 from powers {1, 2, 4, 8}
            i64 acc = 0;
            for (int bit = 3; bit >= 0; --bit) {
                i64 pw = 1LL << bit;
                if (d & pw) {
                    if (acc == 0) acc = pw;
                    else {
                        acc = push(acc, pw, OP_ADD);
                        if (acc < 0) return false;
                    }
                }
            }
            return acc == d;
        };

        std::vector<int> nibs;
        i64 tmp = T;
        while (tmp > 0) {
            nibs.push_back(static_cast<int>(tmp & 15LL));
            tmp >>= 4;
        }
        std::reverse(nibs.begin(), nibs.end());
        if (ensure_digit(nibs[0])) {
            i64 cur = nibs[0];
            bool ok = true;
            for (size_t i = 1; i < nibs.size(); ++i) {
                cur = push(cur, 16, OP_MUL);
                if (cur < 0) { ok = false; break; }
                if (nibs[i] > 0) {
                    if (!ensure_digit(nibs[i])) { ok = false; break; }
                    cur = push(cur, nibs[i], OP_ADD);
                    if (cur < 0) { ok = false; break; }
                }
            }
            if (ok && cur == T) return out;
        }
        // Fallback reset to pure binary if radix-16 hit any tight value_limit edge
        out.clear();
        have.clear();
        for (uint16_t id : st.active_nodes) have.insert(static_cast<i64>(st.dag[id].val));
        if (!have.count(1)) push(static_cast<i64>(st.dag[0].val), static_cast<i64>(st.dag[0].val), OP_DIV);
        if (!have.count(2)) push(1, 1, OP_ADD);
    }

    int msb = bitlen64(T) - 1;
    i64 cur = 1;
    for (int b = msb - 1; b >= 0; --b) {
        cur = push(cur, cur, OP_ADD);
        if (cur < 0) return {};
        if ((T >> b) & 1LL) {
            cur = push(cur, 1, OP_ADD);
            if (cur < 0) return {};
        }
    }
    return out;
}

enum BackType : uint8_t {
    BT_ROOT = 0,
    BT_ADD_V,       // parent = x + v
    BT_SUB_V,       // parent = x - v
    BT_RSUB_V,      // parent = v - x
    BT_MUL_V,       // parent = x * v
    BT_DIV_V,       // parent = x / v
    BT_RDIV_V,      // parent = v / x
    BT_DBL,         // parent = x + x
    BT_SQR,         // parent = x * x
    BT_ADD_R1,      // parent = x + r1
    BT_SUB_R1,      // parent = x - r1
    BT_RSUB_R1,     // parent = r1 - x
    BT_MUL_R1,      // parent = x * r1
    BT_DIV_R1,      // parent = x / r1
    BT_QMUL_ADD_V,  // parent = x * v1 + v2
    BT_QMUL_SUB_V,  // parent = x * v1 - v2
    BT_QMUL_RSUB_V, // parent = v2 - x * v1
    BT_R2_ADD_X,    // parent = (r1 * v1) + x
    BT_R2_SUB_X,    // parent = (r1 * v1) - x
    BT_X_SUB_R2,    // parent = x - (r1 * v1)
    BT_QMUL_ADD_R1, // parent = x * v1 + r1
    BT_QMUL_SUB_R1, // parent = x * v1 - r1
    BT_R1MUL_ADD_V, // parent = x * r1 + v1
    BT_R1MUL_SUB_V, // parent = x * r1 - v1
    BT_R1MUL_ADD_R1,// parent = x * r1 + r1_b
    BT_R1MUL_SUB_R1,// parent = x * r1 - r1_b
    BT_R1R1_ADD_X,  // parent = (r1 * r1_b) + x
    BT_R1R1_SUB_X,  // parent = (r1 * r1_b) - x
};

struct BackNode {
    i64 val = 0;
    int g = 0;
    double f = 0.0;
    int parent_idx = -1;
    uint8_t btype = BT_ROOT;
    uint16_t n1 = 0, n2 = 0;
    R1Entry r1{};
    R1Entry r1_b{};
};

static std::vector<ChainStep> find_short_chain_for_target(
    i64 T, const BeamState& st, const R1HashTable& r1, i64 vl,
    FactorCache& fcache, int mini_beam_w = 56, int max_depth = 10) {
    if (st.has_val(T)) return {};

    // Direct 1-op check
    R1Entry e1;
    if (r1.find(T, e1)) {
        return {ChainStep{T, static_cast<i64>(st.dag[e1.p1].val),
                          static_cast<i64>(st.dag[e1.p2].val), e1.op}};
    }

    // Direct 2-op check
    TwoOpRecipe rec2 = check_r2_quick(T, st, r1, vl);
    if (rec2.found) {
        std::vector<ChainStep> ch;
        i64 u = rec2.r1_step.val;
        ch.push_back(ChainStep{u, static_cast<i64>(st.dag[rec2.r1_step.p1].val),
                               static_cast<i64>(st.dag[rec2.r1_step.p2].val), rec2.r1_step.op});
        if (rec2.v_node == 0xFFFF) {
            ch.push_back(ChainStep{T, u, u, rec2.op2});
        } else {
            i64 vv = static_cast<i64>(st.dag[rec2.v_node].val);
            if (rec2.u_is_left) ch.push_back(ChainStep{T, u, vv, rec2.op2});
            else ch.push_back(ChainStep{T, vv, u, rec2.op2});
        }
        return ch;
    }

    // Helper: reconstruct forward chain from a BackNode + terminal recipe
    std::vector<BackNode> pool;
    pool.reserve(2048);

    auto reconstruct_from = [&](int bidx, const std::vector<ChainStep>& term_steps) -> std::vector<ChainStep> {
        std::vector<ChainStep> chain = term_steps;
        int cur = bidx;
        while (cur >= 0 && pool[cur].parent_idx >= 0) {
            const BackNode& bn = pool[cur];
            i64 x = bn.val;
            i64 pv = pool[bn.parent_idx].val;
            auto emit_r1 = [&](const R1Entry& re) {
                chain.push_back(ChainStep{re.val, static_cast<i64>(st.dag[re.p1].val),
                                          static_cast<i64>(st.dag[re.p2].val), re.op});
            };
            switch (bn.btype) {
                case BT_ADD_V:
                    chain.push_back(ChainStep{pv, x, static_cast<i64>(st.dag[bn.n1].val), OP_ADD});
                    break;
                case BT_SUB_V:
                    chain.push_back(ChainStep{pv, x, static_cast<i64>(st.dag[bn.n1].val), OP_SUB});
                    break;
                case BT_RSUB_V:
                    chain.push_back(ChainStep{pv, static_cast<i64>(st.dag[bn.n1].val), x, OP_SUB});
                    break;
                case BT_MUL_V:
                    chain.push_back(ChainStep{pv, x, static_cast<i64>(st.dag[bn.n1].val), OP_MUL});
                    break;
                case BT_DIV_V:
                    chain.push_back(ChainStep{pv, x, static_cast<i64>(st.dag[bn.n1].val), OP_DIV});
                    break;
                case BT_RDIV_V:
                    chain.push_back(ChainStep{pv, static_cast<i64>(st.dag[bn.n1].val), x, OP_DIV});
                    break;
                case BT_DBL:
                    chain.push_back(ChainStep{pv, x, x, OP_ADD});
                    break;
                case BT_SQR:
                    chain.push_back(ChainStep{pv, x, x, OP_MUL});
                    break;
                case BT_ADD_R1:
                    emit_r1(bn.r1);
                    chain.push_back(ChainStep{pv, x, bn.r1.val, OP_ADD});
                    break;
                case BT_SUB_R1:
                    emit_r1(bn.r1);
                    chain.push_back(ChainStep{pv, x, bn.r1.val, OP_SUB});
                    break;
                case BT_RSUB_R1:
                    emit_r1(bn.r1);
                    chain.push_back(ChainStep{pv, bn.r1.val, x, OP_SUB});
                    break;
                case BT_MUL_R1:
                    emit_r1(bn.r1);
                    chain.push_back(ChainStep{pv, x, bn.r1.val, OP_MUL});
                    break;
                case BT_DIV_R1:
                    emit_r1(bn.r1);
                    chain.push_back(ChainStep{pv, x, bn.r1.val, OP_DIV});
                    break;
                case BT_QMUL_ADD_V: {
                    i64 v1 = static_cast<i64>(st.dag[bn.n1].val);
                    i64 v2 = static_cast<i64>(st.dag[bn.n2].val);
                    i64 mid = x * v1;
                    chain.push_back(ChainStep{mid, x, v1, OP_MUL});
                    chain.push_back(ChainStep{pv, mid, v2, OP_ADD});
                    break;
                }
                case BT_QMUL_SUB_V: {
                    i64 v1 = static_cast<i64>(st.dag[bn.n1].val);
                    i64 v2 = static_cast<i64>(st.dag[bn.n2].val);
                    i64 mid = x * v1;
                    chain.push_back(ChainStep{mid, x, v1, OP_MUL});
                    chain.push_back(ChainStep{pv, mid, v2, OP_SUB});
                    break;
                }
                case BT_QMUL_RSUB_V: {
                    i64 v1 = static_cast<i64>(st.dag[bn.n1].val);
                    i64 v2 = static_cast<i64>(st.dag[bn.n2].val);
                    i64 mid = x * v1;
                    chain.push_back(ChainStep{mid, x, v1, OP_MUL});
                    chain.push_back(ChainStep{pv, v2, mid, OP_SUB});
                    break;
                }
                case BT_R2_ADD_X: {
                    emit_r1(bn.r1);
                    i64 v1 = static_cast<i64>(st.dag[bn.n1].val);
                    i64 mid = bn.r1.val * v1;
                    chain.push_back(ChainStep{mid, bn.r1.val, v1, OP_MUL});
                    chain.push_back(ChainStep{pv, mid, x, OP_ADD});
                    break;
                }
                case BT_R2_SUB_X: {
                    emit_r1(bn.r1);
                    i64 v1 = static_cast<i64>(st.dag[bn.n1].val);
                    i64 mid = bn.r1.val * v1;
                    chain.push_back(ChainStep{mid, bn.r1.val, v1, OP_MUL});
                    chain.push_back(ChainStep{pv, mid, x, OP_SUB});
                    break;
                }
                case BT_X_SUB_R2: {
                    emit_r1(bn.r1);
                    i64 v1 = static_cast<i64>(st.dag[bn.n1].val);
                    i64 mid = bn.r1.val * v1;
                    chain.push_back(ChainStep{mid, bn.r1.val, v1, OP_MUL});
                    chain.push_back(ChainStep{pv, x, mid, OP_SUB});
                    break;
                }
                case BT_QMUL_ADD_R1: {
                    emit_r1(bn.r1);
                    i64 v1 = static_cast<i64>(st.dag[bn.n1].val);
                    i64 mid = x * v1;
                    chain.push_back(ChainStep{mid, x, v1, OP_MUL});
                    chain.push_back(ChainStep{pv, mid, bn.r1.val, OP_ADD});
                    break;
                }
                case BT_QMUL_SUB_R1: {
                    emit_r1(bn.r1);
                    i64 v1 = static_cast<i64>(st.dag[bn.n1].val);
                    i64 mid = x * v1;
                    chain.push_back(ChainStep{mid, x, v1, OP_MUL});
                    chain.push_back(ChainStep{pv, mid, bn.r1.val, OP_SUB});
                    break;
                }
                case BT_R1MUL_ADD_V: {
                    emit_r1(bn.r1);
                    i64 v1 = static_cast<i64>(st.dag[bn.n1].val);
                    i64 mid = x * bn.r1.val;
                    chain.push_back(ChainStep{mid, x, bn.r1.val, OP_MUL});
                    chain.push_back(ChainStep{pv, mid, v1, OP_ADD});
                    break;
                }
                case BT_R1MUL_SUB_V: {
                    emit_r1(bn.r1);
                    i64 v1 = static_cast<i64>(st.dag[bn.n1].val);
                    i64 mid = x * bn.r1.val;
                    chain.push_back(ChainStep{mid, x, bn.r1.val, OP_MUL});
                    chain.push_back(ChainStep{pv, mid, v1, OP_SUB});
                    break;
                }
                case BT_R1MUL_ADD_R1: {
                    emit_r1(bn.r1);
                    emit_r1(bn.r1_b);
                    i64 mid = x * bn.r1.val;
                    chain.push_back(ChainStep{mid, x, bn.r1.val, OP_MUL});
                    chain.push_back(ChainStep{pv, mid, bn.r1_b.val, OP_ADD});
                    break;
                }
                case BT_R1MUL_SUB_R1: {
                    emit_r1(bn.r1);
                    emit_r1(bn.r1_b);
                    i64 mid = x * bn.r1.val;
                    chain.push_back(ChainStep{mid, x, bn.r1.val, OP_MUL});
                    chain.push_back(ChainStep{pv, mid, bn.r1_b.val, OP_SUB});
                    break;
                }
                case BT_R1R1_ADD_X: {
                    emit_r1(bn.r1);
                    emit_r1(bn.r1_b);
                    i64 mid = bn.r1.val * bn.r1_b.val;
                    chain.push_back(ChainStep{mid, bn.r1.val, bn.r1_b.val, OP_MUL});
                    chain.push_back(ChainStep{pv, mid, x, OP_ADD});
                    break;
                }
                case BT_R1R1_SUB_X: {
                    emit_r1(bn.r1);
                    emit_r1(bn.r1_b);
                    i64 mid = bn.r1.val * bn.r1_b.val;
                    chain.push_back(ChainStep{mid, bn.r1.val, bn.r1_b.val, OP_MUL});
                    chain.push_back(ChainStep{pv, mid, x, OP_SUB});
                    break;
                }
                default:
                    break;
            }
            cur = bn.parent_idx;
        }
        return chain;
    };

    int best_cost = INF_INT;
    std::vector<ChainStep> best_chain;

    auto fast_h = [&](i64 x) -> double {
        if (st.has_val(x)) return 0.0;
        if (r1.contains(x)) return 1.0;
        double h = std::max(2.0, static_cast<double>(bitlen64(x)) / 5.8);
        // Closest in V
        auto it = std::lower_bound(st.sorted_vals.begin(), st.sorted_vals.end(), x);
        if (it != st.sorted_vals.end()) {
            double c = 1.0 + approx_delta_cost(*it - x, st, r1);
            if (c < h) h = c;
        }
        if (it != st.sorted_vals.begin()) {
            --it;
            double c = 1.0 + approx_delta_cost(x - *it, st, r1);
            if (c < h) h = c;
        }
        return h;
    };

    // Check 3-op terminals (R1 op R1 via small R1 or exact factor split)
    auto try_terminal = [&](int bidx) {
        const BackNode& bn = pool[bidx];
        i64 x = bn.val;
        if (bn.g >= best_cost) return;

        if (st.has_val(x)) {
            if (bn.g < best_cost) {
                best_cost = bn.g;
                best_chain = reconstruct_from(bidx, {});
            }
            return;
        }
        R1Entry re;
        if (bn.g + 1 < best_cost && r1.find(x, re)) {
            best_cost = bn.g + 1;
            best_chain = reconstruct_from(
                bidx, {ChainStep{x, static_cast<i64>(st.dag[re.p1].val),
                                 static_cast<i64>(st.dag[re.p2].val), re.op}});
            return;
        }
        if (bn.g + 2 < best_cost) {
            TwoOpRecipe r2 = check_r2_quick(x, st, r1, vl);
            if (r2.found) {
                std::vector<ChainStep> ts;
                i64 u = r2.r1_step.val;
                ts.push_back(ChainStep{u, static_cast<i64>(st.dag[r2.r1_step.p1].val),
                                       static_cast<i64>(st.dag[r2.r1_step.p2].val), r2.r1_step.op});
                if (r2.v_node == 0xFFFF) {
                    ts.push_back(ChainStep{x, u, u, r2.op2});
                } else {
                    i64 vv = static_cast<i64>(st.dag[r2.v_node].val);
                    if (r2.u_is_left) ts.push_back(ChainStep{x, u, vv, r2.op2});
                    else ts.push_back(ChainStep{x, vv, u, r2.op2});
                }
                best_cost = bn.g + 2;
                best_chain = reconstruct_from(bidx, ts);
                return;
            }
        }
        // 3-op check: x = r1_a + r1_b or x = r1_a * r1_b via closest R1 & factorization
        if (bn.g + 3 < best_cost && !r1.sorted_vals.empty()) {
            // Check closest 6 entries in R1 for x = r1_a +- r1_b
            auto it = std::lower_bound(r1.sorted_vals.begin(), r1.sorted_vals.end(), x);
            for (int dir = 0; dir < 2; ++dir) {
                auto jt = it;
                for (int step = 0; step < 3; ++step) {
                    if (dir == 0) {
                        if (jt == r1.sorted_vals.end()) break;
                    } else {
                        if (jt == r1.sorted_vals.begin()) break;
                        --jt;
                    }
                    i64 a = *jt;
                    i64 d = (a > x) ? (a - x) : (x - a);
                    R1Entry ea, ed;
                    if (d > 0 && r1.find(d, ed) && r1.find(a, ea)) {
                        std::vector<ChainStep> ts;
                        ts.push_back(ChainStep{ea.val, static_cast<i64>(st.dag[ea.p1].val),
                                               static_cast<i64>(st.dag[ea.p2].val), ea.op});
                        ts.push_back(ChainStep{ed.val, static_cast<i64>(st.dag[ed.p1].val),
                                               static_cast<i64>(st.dag[ed.p2].val), ed.op});
                        ts.push_back(ChainStep{x, ea.val, ed.val, (a > x) ? OP_SUB : OP_ADD});
                        best_cost = bn.g + 3;
                        best_chain = reconstruct_from(bidx, ts);
                        return;
                    }
                    if (dir == 0) ++jt;
                }
            }
            // Check exact factor split x = r1_a * r1_b
            if (x > 16 && x < (1LL << 54)) {
                const auto& pf = fcache.factor(static_cast<u64>(x), 96);
                if (pf.size() >= 2 && pf.size() <= 14) {
                    // Generate a few balanced divisor candidates
                    std::vector<i64> divs = {1};
                    for (u64 pr : pf) {
                        size_t sz = divs.size();
                        for (size_t k = 0; k < sz && divs.size() < 48; ++k) {
                            i128 nv = static_cast<i128>(divs[k]) * pr;
                            if (nv <= x && nv <= vl) divs.push_back(static_cast<i64>(nv));
                        }
                    }
                    for (i64 d : divs) {
                        if (d <= 1 || d >= x) continue;
                        i64 q = x / d;
                        R1Entry ed, eq;
                        if (r1.find(d, ed) && r1.find(q, eq)) {
                            std::vector<ChainStep> ts;
                            ts.push_back(ChainStep{ed.val, static_cast<i64>(st.dag[ed.p1].val),
                                                   static_cast<i64>(st.dag[ed.p2].val), ed.op});
                            ts.push_back(ChainStep{eq.val, static_cast<i64>(st.dag[eq.p1].val),
                                                   static_cast<i64>(st.dag[eq.p2].val), eq.op});
                            ts.push_back(ChainStep{x, ed.val, eq.val, OP_MUL});
                            best_cost = bn.g + 3;
                            best_chain = reconstruct_from(bidx, ts);
                            return;
                        }
                    }
                }
            }
        }
    };

    pool.push_back(BackNode{T, 0, fast_h(T), -1, BT_ROOT, 0, 0, {}, {}});
    std::vector<int> frontier = {0};

    // Also seed root with exact-division pre-transforms T * v <= vl (for small v in active V)
    for (uint16_t vi : st.active_nodes) {
        i64 v = static_cast<i64>(st.dag[vi].val);
        if (v >= 2 && v <= 64 && static_cast<i128>(T) * v <= vl) {
            i64 tv = T * v;
            int id = static_cast<int>(pool.size());
            pool.push_back(BackNode{tv, 1, 1.0 + fast_h(tv), 0, BT_DIV_V, vi, 0, {}, {}});
            frontier.push_back(id);
            try_terminal(id);
        }
    }

    std::unordered_map<i64, int> best_g;
    best_g.reserve(1024);
    best_g[T] = 0;

    // Pre-collect small values in active V for fast offset scans
    std::vector<uint16_t> small_v;
    for (uint16_t i : st.active_nodes) {
        if (st.dag[i].val <= 4096) small_v.push_back(i);
    }

    // Pre-select log-stratified medium-scale M in R1 across all bit-length bands!
    std::vector<i64> r1_moduli;
    if (!r1.sorted_vals.empty()) {
        static constexpr i64 BANDS[7] = {16LL, 256LL, 4096LL, 65536LL, 1048576LL, 16777216LL, 268435456LL};
        static constexpr size_t QUOTA[6] = {80, 120, 150, 150, 120, 80};
        r1_moduli.reserve(720);
        for (int b = 0; b < 6; ++b) {
            i64 lo = BANDS[b];
            i64 hi = std::min<i64>(BANDS[b + 1], T / 2);
            if (lo >= hi) break;
            auto lo_it = std::lower_bound(r1.sorted_vals.begin(), r1.sorted_vals.end(), lo);
            auto hi_it = std::upper_bound(r1.sorted_vals.begin(), r1.sorted_vals.end(), hi);
            size_t span = (hi_it > lo_it) ? static_cast<size_t>(hi_it - lo_it) : 0;
            if (span == 0) continue;
            size_t step = std::max<size_t>(1, span / QUOTA[b]);
            for (size_t off = 0; off < span; off += step) {
                r1_moduli.push_back(*(lo_it + static_cast<ptrdiff_t>(off)));
            }
        }
    }

    for (int depth = 0; depth < max_depth && !frontier.empty(); ++depth) {
        std::vector<int> next_frontier;
        next_frontier.reserve(frontier.size() * 14);

        auto push_node = [&](i64 nx, int ng, int pidx, uint8_t bt, uint16_t n1, uint16_t n2,
                             const R1Entry& re, const R1Entry& re_b = R1Entry{}) {
            if (nx < 1 || nx > vl || ng >= best_cost) return;
            auto it = best_g.find(nx);
            if (it != best_g.end() && it->second <= ng) return;
            best_g[nx] = ng;
            double f = static_cast<double>(ng) + fast_h(nx);
            if (f >= static_cast<double>(best_cost)) return;
            int nid = static_cast<int>(pool.size());
            pool.push_back(BackNode{nx, ng, f, pidx, bt, n1, n2, re, re_b});
            try_terminal(nid);
            if (ng + 1 < best_cost) next_frontier.push_back(nid);
        };

        for (size_t fi = 0; fi < frontier.size(); ++fi) {
            int bidx = frontier[fi];
            if (pool[bidx].g + 1 >= best_cost) continue;
            const i64 x = pool[bidx].val;
            const int g = pool[bidx].g;

            // 1. Even halving & exact square root
            if ((x & 1LL) == 0 && x > 2) {
                push_node(x / 2, g + 1, bidx, BT_DBL, 0, 0, {});
            }
            i64 sq = exact_isqrt(x);
            if (sq > 1 && static_cast<i128>(sq) * sq == x) {
                push_node(sq, g + 1, bidx, BT_SQR, 0, 0, {});
            }

            // 2. Direct closest V additions/subtractions (top 4 above & below)
            auto vit = std::lower_bound(st.sorted_vals.begin(), st.sorted_vals.end(), x);
            {
                auto jt = vit;
                for (int k = 0; k < 4 && jt != st.sorted_vals.end(); ++k, ++jt) {
                    i64 v = *jt;
                    if (v > x) {
                        uint16_t vn = st.val_to_node.at(v);
                        push_node(v - x, g + 1, bidx, BT_RSUB_V, vn, 0, {});
                        if (v % x == 0) push_node(v / x, g + 1, bidx, BT_RDIV_V, vn, 0, {});
                    }
                }
                jt = vit;
                for (int k = 0; k < 4 && jt != st.sorted_vals.begin(); ++k) {
                    --jt;
                    i64 v = *jt;
                    if (v < x) {
                        uint16_t vn = st.val_to_node.at(v);
                        push_node(x - v, g + 1, bidx, BT_ADD_V, vn, 0, {});
                    }
                }
            }

            // 3. Direct closest R1 additions/subtractions (top 3 above & below)
            if (!r1.sorted_vals.empty() && g + 2 < best_cost) {
                auto rit = std::lower_bound(r1.sorted_vals.begin(), r1.sorted_vals.end(), x);
                auto jt = rit;
                for (int k = 0; k < 3 && jt != r1.sorted_vals.end(); ++k, ++jt) {
                    i64 rv = *jt;
                    R1Entry re;
                    if (rv > x && r1.find(rv, re)) {
                        push_node(rv - x, g + 2, bidx, BT_RSUB_R1, 0, 0, re);
                    }
                }
                jt = rit;
                for (int k = 0; k < 3 && jt != r1.sorted_vals.begin(); ++k) {
                    --jt;
                    i64 rv = *jt;
                    R1Entry re;
                    if (rv < x && r1.find(rv, re)) {
                        push_node(x - rv, g + 2, bidx, BT_ADD_R1, 0, 0, re);
                    }
                }
            }

            // 4. All V divisors, near-multiples x = q*u +- rem (rem in V OR rem in R1!),
            //    PLUS Unified M-in-R1 jumps (x = q*M +- rem with rem in V U R1)!
            struct QMove {
                double rank;
                i64 nx;
                int ng;
                uint8_t bt;
                uint16_t n1, n2;
                R1Entry re;
                R1Entry re_b;
            };
            std::vector<QMove> qmoves;
            qmoves.reserve(48);

            for (uint16_t ui : st.active_nodes) {
                i64 u = static_cast<i64>(st.dag[ui].val);
                if (u < 2) continue;
                if (x > u && (x % u) == 0) {
                    push_node(x / u, g + 1, bidx, BT_MUL_V, ui, 0, {});
                }
                if (u < x) {
                    i64 q0 = x / u;
                    i64 r0 = x - q0 * u;
                    if (r0 > 0) {
                        // Case A: x = q0 * u + r0
                        auto rit = st.val_to_node.find(r0);
                        if (rit != st.val_to_node.end()) {
                            qmoves.push_back({static_cast<double>(g + 2) + bitlen64(q0) / 5.8, q0,
                                              g + 2, BT_QMUL_ADD_V, ui, rit->second, {}, {}});
                        } else if (g + 3 < best_cost) {
                            R1Entry rre;
                            if (r1.find(r0, rre)) {
                                qmoves.push_back({static_cast<double>(g + 3) + bitlen64(q0) / 5.8,
                                                  q0, g + 3, BT_QMUL_ADD_R1, ui, 0, rre, {}});
                            }
                        }
                        // Case B: x = (q0 + 1) * u - (u - r0)
                        i64 q1 = q0 + 1;
                        i64 r1_rem = u - r0;
                        if (static_cast<i128>(q1) * u <= vl) {
                            auto rit2 = st.val_to_node.find(r1_rem);
                            if (rit2 != st.val_to_node.end()) {
                                qmoves.push_back({static_cast<double>(g + 2) + bitlen64(q1) / 5.8,
                                                  q1, g + 2, BT_QMUL_SUB_V, ui, rit2->second, {}, {}});
                            } else if (g + 3 < best_cost) {
                                R1Entry rre;
                                if (r1.find(r1_rem, rre)) {
                                    qmoves.push_back({static_cast<double>(g + 3) + bitlen64(q1) / 5.8,
                                                      q1, g + 3, BT_QMUL_SUB_R1, ui, 0, rre, {}});
                                }
                            }
                        }
                        // Case C: branch to small remainder if q in R1 (cost +3)
                        if (g + 3 < best_cost) {
                            R1Entry qre;
                            if (r0 < x / 2 && r1.find(q0, qre)) {
                                qmoves.push_back({static_cast<double>(g + 3) + bitlen64(r0) / 5.8,
                                                  r0, g + 3, BT_R2_ADD_X, ui, 0, qre, {}});
                            }
                            if (r1_rem < x / 2 && static_cast<i128>(q1) * u <= vl && r1.find(q1, qre)) {
                                qmoves.push_back({static_cast<double>(g + 3) + bitlen64(r1_rem) / 5.8,
                                                  r1_rem, g + 3, BT_R2_SUB_X, ui, 0, qre, {}});
                            }
                        }
                    }
                }
                if (u <= 32 && g <= 2 && static_cast<i128>(x) * u <= vl) {
                    i64 xu = x * u;
                    auto it = std::lower_bound(st.sorted_vals.begin(), st.sorted_vals.end(), xu);
                    bool near = (it != st.sorted_vals.end() && (*it - xu) < x / 8) ||
                                (it != st.sorted_vals.begin() && (xu - *std::prev(it)) < x / 8);
                    if (near) push_node(xu, g + 1, bidx, BT_DIV_V, ui, 0, {});
                }
            }

            // 5. UNIFIED M-in-R1 Residue Jumps (top 9 frontier nodes per layer -> super fast!)
            //    Shrinks 50-bit random targets by 16-24 bits in a single 3- or 4-op jump!
            if (fi < 9 && x > 256 && g + 3 < best_cost && !r1_moduli.empty()) {
                for (i64 M : r1_moduli) {
                    if (M >= x) break;
                    i64 q0 = x / M;
                    if (q0 < 2) continue;
                    i64 r0 = x - q0 * M;
                    if (r0 == 0) {
                        R1Entry mre;
                        if (r1.find(M, mre)) {
                            qmoves.push_back({static_cast<double>(g + 2) + bitlen64(q0) / 5.8, q0,
                                              g + 2, BT_MUL_R1, 0, 0, mre, {}});
                        }
                        continue;
                    }
                    // Check r0 in V (+3) or r0 in R1 (+4)
                    auto vit0 = st.val_to_node.find(r0);
                    if (vit0 != st.val_to_node.end()) {
                        R1Entry mre;
                        if (r1.find(M, mre)) {
                            qmoves.push_back({static_cast<double>(g + 3) + bitlen64(q0) / 5.8, q0,
                                              g + 3, BT_R1MUL_ADD_V, vit0->second, 0, mre, {}});
                        }
                    } else if (g + 4 < best_cost && r1.contains(r0)) {
                        R1Entry mre, rre;
                        if (r1.find(M, mre) && r1.find(r0, rre)) {
                            qmoves.push_back({static_cast<double>(g + 4) + bitlen64(q0) / 5.8, q0,
                                              g + 4, BT_R1MUL_ADD_R1, 0, 0, mre, rre});
                        }
                    }
                    // Check M - r0 in V (+3) or M - r0 in R1 (+4)
                    i64 q1 = q0 + 1;
                    i64 r1_rem = M - r0;
                    if (static_cast<i128>(q1) * M <= vl) {
                        auto vit1 = st.val_to_node.find(r1_rem);
                        if (vit1 != st.val_to_node.end()) {
                            R1Entry mre;
                            if (r1.find(M, mre)) {
                                qmoves.push_back({static_cast<double>(g + 3) + bitlen64(q1) / 5.8,
                                                  q1, g + 3, BT_R1MUL_SUB_V, vit1->second, 0, mre, {}});
                            }
                        } else if (g + 4 < best_cost && r1.contains(r1_rem)) {
                            R1Entry mre, rre;
                            if (r1.find(M, mre) && r1.find(r1_rem, rre)) {
                                qmoves.push_back({static_cast<double>(g + 4) + bitlen64(q1) / 5.8,
                                                  q1, g + 4, BT_R1MUL_SUB_R1, 0, 0, mre, rre});
                            }
                        }
                    }
                }
            }

            // 5b. 60-bit Symmetric R1 * R1 +/- rem MITM Jump (top 6 frontier nodes when x >= 2^28)
            //     Matches top ~30 bits of x via M * q (both in R1), leaving a tiny residual rem!
            if (fi < 6 && x >= (1LL << 26) && g + 4 < best_cost && !r1.sorted_vals.empty()) {
                i64 rt = exact_isqrt(x);
                auto it = std::lower_bound(r1.sorted_vals.begin(), r1.sorted_vals.end(), rt);
                auto check_mitm_M = [&](i64 M) {
                    if (M < 16 || M >= x) return;
                    i64 q = (x + M / 2) / M;
                    if (q < 2) return;
                    i128 prod = static_cast<i128>(q) * M;
                    if (prod > vl) return;
                    i64 rem = static_cast<i64>(prod > x ? (prod - x) : (x - prod));
                    if (rem == 0) {
                        R1Entry mre, qre;
                        if (r1.find(M, mre) && r1.find(q, qre)) {
                            qmoves.push_back({static_cast<double>(g + 2), q, g + 2, BT_MUL_R1,
                                              0, 0, mre, {}});
                        }
                        return;
                    }
                    if (rem >= x / 64) return;
                    // Is q in V (cost +3) or q in R1 (cost +4)?
                    auto vitq = st.val_to_node.find(q);
                    if (vitq != st.val_to_node.end()) {
                        R1Entry mre;
                        if (r1.find(M, mre)) {
                            uint8_t bt = (prod < x) ? BT_R2_ADD_X : BT_R2_SUB_X;
                            qmoves.push_back({static_cast<double>(g + 3) + bitlen64(rem) / 5.8,
                                              rem, g + 3, bt, vitq->second, 0, mre, {}});
                        }
                    } else if (r1.contains(q)) {
                        R1Entry mre, qre;
                        if (r1.find(M, mre) && r1.find(q, qre)) {
                            uint8_t bt = (prod < x) ? BT_R1R1_ADD_X : BT_R1R1_SUB_X;
                            qmoves.push_back({static_cast<double>(g + 4) + bitlen64(rem) / 5.8,
                                              rem, g + 4, bt, 0, 0, mre, qre});
                        }
                    }
                };
                // Scan 60 entries in R1 around sqrt(x)
                auto jt = it;
                for (int k = 0; k < 35 && jt != r1.sorted_vals.end(); ++k, ++jt) check_mitm_M(*jt);
                jt = it;
                for (int k = 0; k < 35 && jt != r1.sorted_vals.begin(); ++k) {
                    --jt;
                    check_mitm_M(*jt);
                }
            }

            // Small-offset shifts x +- v (for small v in V) that expose evenness
            for (uint16_t si : small_v) {
                i64 sv = static_cast<i64>(st.dag[si].val);
                if (sv >= x) continue;
                if (((x - sv) & 1LL) == 0 && (x & 1LL) != 0) {
                    push_node(x - sv, g + 1, bidx, BT_ADD_V, si, 0, {});
                }
                if (static_cast<i128>(x) + sv <= vl && (((x + sv) & 1LL) == 0) && (x & 1LL) != 0) {
                    push_node(x + sv, g + 1, bidx, BT_SUB_V, si, 0, {});
                }
            }

            // Factor-guided division by R1 when x is moderate/factored
            if (fi < 8 && x > 64 && x < (1LL << 54) && g + 2 < best_cost) {
                const auto& pf = fcache.factor(static_cast<u64>(x), 80);
                if (pf.size() >= 2 && pf.size() <= 14) {
                    std::vector<i64> divs = {1};
                    for (u64 pr : pf) {
                        size_t sz = divs.size();
                        for (size_t k = 0; k < sz && divs.size() < 40; ++k) {
                            i128 nv = static_cast<i128>(divs[k]) * pr;
                            if (nv <= x && nv <= vl) divs.push_back(static_cast<i64>(nv));
                        }
                    }
                    for (i64 d : divs) {
                        if (d <= 2 || d >= x) continue;
                        R1Entry dre;
                        if (r1.find(d, dre)) {
                            qmoves.push_back({static_cast<double>(g + 2) + bitlen64(x / d) / 5.8,
                                              x / d, g + 2, BT_MUL_R1, 0, 0, dre, {}});
                        }
                    }
                }
            }

            if (qmoves.size() > 16) {
                std::nth_element(qmoves.begin(), qmoves.begin() + 16, qmoves.end(),
                                 [](const QMove& a, const QMove& b) { return a.rank < b.rank; });
                qmoves.resize(16);
            }
            for (const auto& qm : qmoves) {
                push_node(qm.nx, qm.ng, bidx, qm.bt, qm.n1, qm.n2, qm.re, qm.re_b);
            }
        }

        if (next_frontier.empty()) break;
        std::sort(next_frontier.begin(), next_frontier.end(), [&](int a, int b) {
            if (pool[a].f != pool[b].f) return pool[a].f < pool[b].f;
            return pool[a].val < pool[b].val;
        });
        if (static_cast<int>(next_frontier.size()) > mini_beam_w) {
            next_frontier.resize(static_cast<size_t>(mini_beam_w));
        }
        frontier = std::move(next_frontier);
        if (best_cost <= depth + 2) break;
    }

    if (!best_chain.empty()) return best_chain;
    return build_fallback_chain_for_val(T, st, vl);
}

// ============================================================================
// 8. Global Multi-Target Helper Node Move Selector (1 op from V)
// ============================================================================

static std::vector<R1Entry> select_top_helper_nodes(
    const BeamState& st, const R1HashTable& r1, const Puzzle& p,
    const std::vector<i64>& targets, const std::vector<double>& cur_tcost,
    const std::vector<GuidedAtom>& atoms, bool use_atoms, FastRng& rng, int max_helpers = 4) {
    if (r1.sorted_vals.empty()) return {};
    const int NT = static_cast<int>(targets.size());
    std::vector<int> uncov;
    for (int k = 0; k < NT; ++k) {
        if (!(k < 64 && (st.covered_mask & (1ULL << k)))) uncov.push_back(k);
    }
    if (uncov.empty()) return {};

    // Collect high-leverage candidate values w in R1
    std::vector<i64> cands;
    cands.reserve(320);
    auto add_closest_r1 = [&](i64 goal, int rad) {
        auto it = std::lower_bound(r1.sorted_vals.begin(), r1.sorted_vals.end(), goal);
        auto jt = it;
        for (int k = 0; k < rad && jt != r1.sorted_vals.end(); ++k, ++jt) cands.push_back(*jt);
        jt = it;
        for (int k = 0; k < rad && jt != r1.sorted_vals.begin(); ++k) {
            --jt;
            cands.push_back(*jt);
        }
    };

    // 1. Always consider 1 and 2 if missing from V and present in R1
    if (!st.has_val(1) && r1.contains(1)) cands.push_back(1);
    if (!st.has_val(2) && r1.contains(2)) cands.push_back(2);

    // 2. Near guided atoms (and sqrt / quotients of guided atoms)
    if (use_atoms) {
        for (const auto& ga : atoms) {
            if (st.has_val(ga.val)) continue;
            add_closest_r1(ga.val, 2);
            i64 sq = exact_isqrt(ga.val);
            if (sq > 2) add_closest_r1(sq, 1);
            for (size_t vi = 0; vi < std::min<size_t>(st.dag.size(), 16); ++vi) {
                i64 v = static_cast<i64>(st.dag[vi].val);
                if (v >= 2 && ga.val > v) {
                    i64 q = (ga.val + v / 2) / v;
                    if (q >= 2) add_closest_r1(q, 1);
                }
            }
        }
    }

    // 3. Near uncovered targets, target differences, and target/v quotients
    for (int k : uncov) {
        i64 T = targets[k];
        add_closest_r1(T, 2);
        // Target quotients by existing active values
        for (uint16_t vi : st.active_nodes) {
            i64 v = static_cast<i64>(st.dag[vi].val);
            if (v >= 2 && T > v) {
                i64 q = (T + v / 2) / v;
                if (q >= 2 && r1.contains(q)) cands.push_back(q);
            }
        }
    }
    for (size_t a = 0; a < uncov.size(); ++a) {
        for (size_t b = a + 1; b < std::min(uncov.size(), a + 4); ++b) {
            i64 d = targets[uncov[b]] - targets[uncov[a]];
            if (d > 1) add_closest_r1(d, 1);
        }
    }

    // 4. Log-scale diverse values from R1
    {
        const size_t sz = r1.sorted_vals.size();
        for (int s = 0; s < 32; ++s) {
            size_t idx = (sz * static_cast<size_t>(s)) / 32;
            cands.push_back(r1.sorted_vals[idx]);
        }
        // Small utility values
        for (size_t i = 0; i < std::min<size_t>(sz, 24); ++i) cands.push_back(r1.sorted_vals[i]);
    }

    std::sort(cands.begin(), cands.end());
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());

    // Compute existing log2-scale occupancy of V for scale-filling bonus
    std::array<int, 64> scale_occ{};
    for (const auto& dn : st.dag) {
        int b = bitlen64(static_cast<i64>(dn.val));
        if (b < 64) ++scale_occ[b];
    }

    struct ScoredHelper {
        double gain;
        i64 val;
    };
    std::vector<ScoredHelper> scored;
    scored.reserve(cands.size());

    u64 uncov_mask = 0;
    for (int k : uncov) if (k < 64) uncov_mask |= (1ULL << k);

    for (i64 w : cands) {
        if (st.has_val(w)) continue;
        double gain = 0.0;
        for (int k : uncov) {
            i64 T = targets[k];
            double old_c = cur_tcost[k];
            if (old_c <= 1.0) continue;
            double new_c = old_c;

            // Direct distance T <-> w
            i64 diff = (T > w) ? (T - w) : (w - T);
            double c_dist = 1.0 + approx_delta_cost(diff, st, r1);
            if (c_dist < new_c) new_c = c_dist;

            // Exact 2-op check via T +- w in R1 or T / w in R1
            if (r1.contains(diff)) new_c = std::min(new_c, 2.0);
            if (w > 1 && (T % w) == 0) {
                i64 q = T / w;
                if (st.has_val(q)) new_c = std::min(new_c, 1.0);
                else if (r1.contains(q)) new_c = std::min(new_c, 2.0);
            }
            if (w > 1 && static_cast<i128>(T) * w <= p.value_limit && r1.contains(T * w)) {
                new_c = std::min(new_c, 2.0);
            }

            // Near-multiple T ~= q * w +- rem
            if (w >= 2 && w < T) {
                i64 q = (T + w / 2) / w;
                if (q >= 2 && static_cast<i128>(q) * w <= p.value_limit) {
                    i64 prod = q * w;
                    i64 rem = (prod > T) ? (prod - T) : (T - prod);
                    double c_mul = approx_delta_cost(q, st, r1) + 1.0 +
                                   ((rem == 0) ? 0.0 : (1.0 + approx_delta_cost(rem, st, r1)));
                    if (c_mul < new_c) new_c = c_mul;
                }
            }
            if (new_c < old_c) gain += (old_c - new_c);
        }

        // Atom proximity/divisibility bonus
        if (use_atoms) {
            for (const auto& ga : atoms) {
                if (st.has_val(ga.val)) continue;
                int rem_sup = __builtin_popcountll(ga.mask & uncov_mask);
                if (rem_sup < 2) continue;
                if (w == ga.val) {
                    gain += 2.2 * static_cast<double>(rem_sup);
                } else if (w > 2 && ga.val > w && (ga.val % w) == 0) {
                    gain += 0.8 * static_cast<double>(rem_sup);
                } else if (std::abs(ga.val - w) <= 64) {
                    gain += 0.9 * static_cast<double>(rem_sup);
                }
            }
        }

        // Small early bootstrap bonus
        if (st.dag.size() < 20) {
            if (w == 1 || w == 2) gain += 1.5;
            int b = bitlen64(w);
            if (b < 64 && scale_occ[b] == 0) gain += 0.4;
        }
        gain += rng.uniform01() * 0.05;
        if (gain > 0.35) scored.push_back({gain, w});
    }

    std::sort(scored.begin(), scored.end(),
              [](const ScoredHelper& a, const ScoredHelper& b) { return a.gain > b.gain; });

    std::vector<R1Entry> out;
    out.reserve(static_cast<size_t>(max_helpers));
    for (const auto& sh : scored) {
        R1Entry re;
        if (!r1.find(sh.val, re)) continue;
        // Encourage scale diversity among chosen helpers
        bool dup_scale = false;
        int b = bitlen64(sh.val);
        for (const auto& prev : out) {
            if (std::abs(bitlen64(prev.val) - b) <= 1 &&
                std::abs(prev.val - sh.val) <= std::max<i64>(16, sh.val / 16)) {
                dup_scale = true;
                break;
            }
        }
        if (dup_scale && out.size() >= 2) continue;
        out.push_back(re);
        if (static_cast<int>(out.size()) >= max_helpers) break;
    }
    return out;
}

// ============================================================================
// 9. Parallel Value-DAG Beam Search (beam_search_vdag)
// ============================================================================

struct BeamConfig {
    int beam_w = 16;
    double alpha = 1.20;
    bool use_atoms = true;
    int warm_seed_ops = 0;
    int live_cap = 0;  // 0 = unbounded V-DAG; >0 = active-window cap (e.g. 46) for zero-spill!
    u64 seed = 42;
};

static std::vector<std::vector<DagNode>> beam_search_vdag(
    const Puzzle& p, const std::vector<i64>& targets,
    const std::vector<GuidedAtom>& atoms, const BeamConfig& cfg,
    FactorCache& fcache, R1HashTable& r1_ws,
    std::chrono::steady_clock::time_point deadline) {
    const int NT = static_cast<int>(targets.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const u64 all_mask = (NT >= 64) ? ~0ULL : ((1ULL << NT) - 1ULL);
    FastRng rng(cfg.seed);

    // Initialize root state
    BeamState root;
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        i64 v = p.starting_values[i];
        root.dag.push_back(DagNode{static_cast<uint64_t>(v), 0, 0, OP_INPUT});
        if (!root.has_val(v)) {
            root.active_nodes.push_back(static_cast<uint16_t>(i));
            root.val_to_node.emplace(v, static_cast<uint16_t>(i));
            root.val_set_hash ^= splitmix64(static_cast<u64>(v));
            root.sorted_vals.push_back(v);
        }
        auto tit = std::lower_bound(targets.begin(), targets.end(), v);
        if (tit != targets.end() && *tit == v) {
            size_t tidx = static_cast<size_t>(tit - targets.begin());
            if (tidx < 64) root.covered_mask |= (1ULL << tidx);
        }
    }
    std::sort(root.sorted_vals.begin(), root.sorted_vals.end());

    // Optional scale-diverse warm-start bootstrap (builds 1, 2, small/medium diverse anchors!)
    if (cfg.warm_seed_ops > 0 && root.covered_mask != all_mask) {
        std::vector<double> dummy_tc;
        for (int s = 0; s < cfg.warm_seed_ops; ++s) {
            build_r1_for_state(root, p.value_limit, r1_ws);
            if (r1_ws.sorted_vals.empty()) break;
            if (!root.has_val(1) && r1_ws.contains(1)) {
                R1Entry re;
                r1_ws.find(1, re);
                root.add_node(1, re.p1, re.p2, re.op, targets, cfg.live_cap, n_sv, &atoms);
                continue;
            }
            if (!root.has_val(2) && r1_ws.contains(2)) {
                R1Entry re;
                r1_ws.find(2, re);
                root.add_node(2, re.p1, re.p2, re.op, targets, cfg.live_cap, n_sv, &atoms);
                continue;
            }
            if (s < 12) {
                std::array<int, 64> occ{};
                for (uint16_t id : root.active_nodes) {
                    int b = bitlen64(static_cast<i64>(root.dag[id].val));
                    if (b < 64) ++occ[b];
                }
                i64 pick_v = -1;
                double best_sc = -1e9;
                int max_b = bitlen64(targets.back());
                int want_b = std::min(max_b / 2 + 2, 2 + s * 3);
                for (size_t i = 0; i < r1_ws.sorted_vals.size();
                     i += std::max<size_t>(1, r1_ws.sorted_vals.size() / 200)) {
                    i64 v = r1_ws.sorted_vals[i];
                    if (root.has_val(v)) continue;
                    int b = bitlen64(v);
                    double sc = -std::abs(b - want_b) * 1.5 + (occ[b] == 0 ? 3.0 : 0.0) +
                                ((v & 1LL) ? 0.5 : 0.0) + rng.uniform01() * 0.2;
                    if (sc > best_sc) {
                        best_sc = sc;
                        pick_v = v;
                    }
                }
                if (pick_v > 0) {
                    R1Entry re;
                    if (r1_ws.find(pick_v, re)) {
                        root.add_node(re.val, re.p1, re.p2, re.op, targets, cfg.live_cap, n_sv, &atoms);
                        continue;
                    }
                }
            }
            evaluate_state(root, p, targets, r1_ws, cfg.alpha, atoms, cfg.use_atoms, dummy_tc);
            auto helpers = select_top_helper_nodes(root, r1_ws, p, targets, dummy_tc, atoms,
                                                   cfg.use_atoms, rng, 1);
            if (helpers.empty()) break;
            root.add_node(helpers[0].val, helpers[0].p1, helpers[0].p2, helpers[0].op, targets,
                          cfg.live_cap, n_sv, &atoms);
        }
    }

    std::vector<std::vector<DagNode>> completed;
    if (root.covered_mask == all_mask) {
        completed.push_back(root.dag);
        return completed;
    }

    std::vector<BeamState> beam = {std::move(root)};
    std::vector<double> tcosts;

    const int max_steps = std::max(80, NT * 4 + 32);
    int best_completed_sz = INF_INT;

    // Fast incremental child scorer (avoids rebuilding R1 for every speculative candidate!)
    auto fast_score_child = [&](BeamState& child, size_t parent_dag_sz,
                                const std::vector<double>& parent_tc) {
        double sum = 0.0;
        for (int k = 0; k < NT; ++k) {
            if (k < 64 && (child.covered_mask & (1ULL << k))) continue;
            double c = parent_tc[k];
            i64 T = targets[k];
            for (size_t ni = parent_dag_sz; ni < child.dag.size(); ++ni) {
                i64 w = static_cast<i64>(child.dag[ni].val);
                if (w < 1) continue;
                i64 diff = (T > w) ? (T - w) : (w - T);
                if (diff == 0) {
                    c = 0.0;
                    break;
                }
                if (child.has_val(diff)) {
                    c = std::min(c, 1.0);
                    continue;
                }
                double cd = 1.0 + std::max(2.0, static_cast<double>(bitlen64(diff)) / 5.4);
                if (cd < c) c = cd;
                if (w >= 2 && w < T) {
                    if ((T % w) == 0 && child.has_val(T / w)) {
                        c = std::min(c, 1.0);
                        continue;
                    }
                    i64 q = (T + w / 2) / w;
                    if (q >= 2 && static_cast<i128>(q) * w <= p.value_limit) {
                        i128 d128 = static_cast<i128>(T) - static_cast<i128>(q) * w;
                        if (d128 < 0) d128 = -d128;
                        i64 rem = static_cast<i64>(d128);
                        double cq = child.has_val(q) ? 0.0 : std::max(1.5, bitlen64(q) / 5.4);
                        double cr = (rem == 0) ? 0.0 : (child.has_val(rem) ? 1.0 : (1.0 + std::max(1.5, bitlen64(rem) / 5.4)));
                        c = std::min(c, cq + 1.0 + cr);
                    }
                }
            }
            sum += c;
        }
        child.rem_cost_sum = sum;
        double atom_bonus = 0.0;
        if (cfg.use_atoms) {
            u64 uncov_mask = all_mask & ~child.covered_mask;
            for (const auto& ga : atoms) {
                if (child.has_val(ga.val)) {
                    int rem_sup = __builtin_popcountll(ga.mask & uncov_mask);
                    if (rem_sup >= 2) atom_bonus += 0.35 * static_cast<double>(rem_sup);
                }
            }
        }
        child.score = static_cast<double>(child.dag.size() - p.starting_values.size()) +
                      cfg.alpha * sum - atom_bonus + rng.uniform01() * 0.02;
    };

    // Greedy-complete helper: finish remaining targets cleanly if deadline hits mid-beam
    auto greedy_finish = [&](BeamState st) {
        std::vector<double> tc;
        for (int guard = 0; guard < NT + 4 && st.covered_mask != all_mask; ++guard) {
            build_r1_for_state(st, p.value_limit, r1_ws);
            evaluate_state(st, p, targets, r1_ws, cfg.alpha, atoms, cfg.use_atoms, tc);
            int best_k = -1;
            double best_c = 1e30;
            for (int k = 0; k < NT; ++k) {
                if (k < 64 && (st.covered_mask & (1ULL << k))) continue;
                if (tc[k] < best_c) {
                    best_c = tc[k];
                    best_k = k;
                }
            }
            if (best_k < 0) break;
            auto ch = find_short_chain_for_target(targets[best_k], st, r1_ws, p.value_limit,
                                                  fcache, 40, 8);
            if (!apply_chain_to_state(st, ch, targets, p.value_limit, ch.size(),
                                      cfg.live_cap, n_sv, &atoms)) break;
        }
        if (st.covered_mask == all_mask) {
            auto pruned = (cfg.live_cap > 0) ? prune_dag_only_dce(p, st.dag)
                                             : prune_and_dedup_dag(p, st.dag);
            if (!pruned.empty()) {
                best_completed_sz = std::min(best_completed_sz, static_cast<int>(pruned.size()));
                completed.push_back(std::move(pruned));
            }
        }
    };

    for (int step = 0; step < max_steps && !beam.empty(); ++step) {
        if (std::chrono::steady_clock::now() > deadline) {
            if (completed.empty()) greedy_finish(beam[0]);
            break;
        }

        std::vector<BeamState> next_cands;
        next_cands.reserve(beam.size() * 8);

        for (size_t bi = 0; bi < beam.size(); ++bi) {
            if (bi > 0 && std::chrono::steady_clock::now() > deadline) break;
            BeamState& st = beam[bi];
            if (static_cast<int>(st.dag.size()) >= best_completed_sz) continue;

            build_r1_for_state(st, p.value_limit, r1_ws);
            evaluate_state(st, p, targets, r1_ws, cfg.alpha, atoms, cfg.use_atoms, tcosts);
            const size_t parent_sz = st.dag.size();

            // Collect uncovered targets sorted by est_rem_cost
            std::vector<int> uncov;
            uncov.reserve(NT);
            for (int k = 0; k < NT; ++k) {
                if (!(k < 64 && (st.covered_mask & (1ULL << k)))) uncov.push_back(k);
            }
            if (uncov.empty()) {
                auto pruned = prune_and_dedup_dag(p, st.dag);
                if (!pruned.empty()) {
                    best_completed_sz = std::min(best_completed_sz, static_cast<int>(pruned.size()));
                    completed.push_back(std::move(pruned));
                }
                continue;
            }
            std::sort(uncov.begin(), uncov.end(), [&](int a, int b) {
                if (tcosts[a] != tcosts[b]) return tcosts[a] < tcosts[b];
                return targets[a] < targets[b];
            });

            auto push_child = [&](BeamState&& child) {
                if (child.covered_mask == all_mask) {
                    auto pruned = (cfg.live_cap > 0) ? prune_dag_only_dce(p, child.dag)
                                                     : prune_and_dedup_dag(p, child.dag);
                    if (!pruned.empty()) {
                        best_completed_sz = std::min(best_completed_sz, static_cast<int>(pruned.size()));
                        completed.push_back(std::move(pruned));
                    }
                } else if (static_cast<int>(child.dag.size()) < best_completed_sz) {
                    fast_score_child(child, parent_sz, tcosts);
                    next_cands.push_back(std::move(child));
                }
            };

            // ---- MOVE 1: Immediate 1-op / 2-op Target Covers ----
            bool did_1op = false;
            {
                std::vector<int> r1_hits;
                for (int k : uncov) {
                    if (r1_ws.contains(targets[k])) r1_hits.push_back(k);
                }
                if (!r1_hits.empty()) {
                    did_1op = true;
                    BeamState child = st;
                    for (int k : r1_hits) {
                        R1Entry re;
                        if (r1_ws.find(targets[k], re)) {
                            std::vector<i64> pins = {static_cast<i64>(st.dag[re.p1].val),
                                                     static_cast<i64>(st.dag[re.p2].val)};
                            child.add_node(re.val, re.p1, re.p2, re.op, targets,
                                           cfg.live_cap, n_sv, &atoms, &pins);
                        }
                    }
                    push_child(std::move(child));
                }
            }
            if (did_1op) continue;

            int two_op_emitted = 0;
            for (int k : uncov) {
                if (tcosts[k] > 2.5) break;
                TwoOpRecipe r2 = check_r2_quick(targets[k], st, r1_ws, p.value_limit);
                if (r2.found) {
                    BeamState child = st;
                    std::vector<i64> pins = {static_cast<i64>(st.dag[r2.r1_step.p1].val),
                                             static_cast<i64>(st.dag[r2.r1_step.p2].val)};
                    if (r2.v_node != 0xFFFF) pins.push_back(static_cast<i64>(st.dag[r2.v_node].val));
                    uint16_t u_id = child.add_node(r2.r1_step.val, r2.r1_step.p1, r2.r1_step.p2,
                                                   r2.r1_step.op, targets, cfg.live_cap, n_sv,
                                                   &atoms, &pins);
                    pins.push_back(r2.r1_step.val);
                    if (r2.v_node == 0xFFFF) {
                        child.add_node(targets[k], u_id, u_id, r2.op2, targets,
                                       cfg.live_cap, n_sv, &atoms, &pins);
                    } else if (r2.u_is_left) {
                        child.add_node(targets[k], u_id, r2.v_node, r2.op2, targets,
                                       cfg.live_cap, n_sv, &atoms, &pins);
                    } else {
                        child.add_node(targets[k], r2.v_node, u_id, r2.op2, targets,
                                       cfg.live_cap, n_sv, &atoms, &pins);
                    }
                    push_child(std::move(child));
                    if (++two_op_emitted >= 2) break;
                }
            }

            // ---- MOVE 2: Best Single-Target Short Paths (top 2-3 cheapest uncovered targets) ----
            int n_try_t = std::min<int>(static_cast<int>(uncov.size()), (bi < 8 && two_op_emitted == 0) ? 3 : 2);
            int mini_w = (cfg.beam_w >= 24 && bi < 10) ? 48 : 36;
            for (int ti = 0; ti < n_try_t; ++ti) {
                i64 T = targets[uncov[ti]];
                auto chain = find_short_chain_for_target(T, st, r1_ws, p.value_limit, fcache,
                                                         mini_w, 9);
                if (chain.empty()) continue;

                BeamState full_child = st;
                if (apply_chain_to_state(full_child, chain, targets, p.value_limit, chain.size(),
                                         cfg.live_cap, n_sv, &atoms)) {
                    push_child(std::move(full_child));
                }

                if (chain.size() >= 3 && ti == 0 && bi < 10) {
                    size_t pref_len = (chain.size() >= 5) ? 2 : 1;
                    BeamState pref_child = st;
                    if (apply_chain_to_state(pref_child, chain, targets, p.value_limit, pref_len,
                                             cfg.live_cap, n_sv, &atoms) &&
                        pref_child.dag.size() > st.dag.size()) {
                        push_child(std::move(pref_child));
                    }
                }
            }

            // ---- MOVE 3: Global Multi-Target Helper Node Move (1 op from V) ----
            if (bi < 12) {
                int n_helpers = (two_op_emitted > 0) ? 2 : 4;
                auto helpers = select_top_helper_nodes(st, r1_ws, p, targets, tcosts, atoms,
                                                       cfg.use_atoms, rng, n_helpers);
                for (const auto& he : helpers) {
                    BeamState child = st;
                    std::vector<i64> pins = {static_cast<i64>(st.dag[he.p1].val),
                                             static_cast<i64>(st.dag[he.p2].val)};
                    child.add_node(he.val, he.p1, he.p2, he.op, targets,
                                   cfg.live_cap, n_sv, &atoms, &pins);
                    push_child(std::move(child));
                }
            }

            // ---- MOVE 4: Guided-Atom Direct Chain Injection (for multi-target hubs) ----
            if (cfg.use_atoms && !atoms.empty() && bi < 5) {
                u64 uncov_mask = all_mask & ~st.covered_mask;
                int injected = 0;
                for (const auto& ga : atoms) {
                    if (st.has_val(ga.val)) continue;
                    int rem_sup = __builtin_popcountll(ga.mask & uncov_mask);
                    if (rem_sup < 3 && !(rem_sup == 2 && ga.val >= 10000)) continue;
                    auto chain = find_short_chain_for_target(ga.val, st, r1_ws, p.value_limit,
                                                             fcache, 36, 8);
                    if (chain.empty() || chain.size() > 8) continue;
                    BeamState child = st;
                    if (apply_chain_to_state(child, chain, targets, p.value_limit, chain.size(),
                                             cfg.live_cap, n_sv, &atoms)) {
                        push_child(std::move(child));
                        if (++injected >= 2) break;
                    }
                }
            }
        }

        if (next_cands.empty()) break;

        // ---- Deduplicate & Prune Beam (ZERO extra build_r1_for_state calls!) ----
        struct DedupKey {
            u64 cmask;
            u64 vhash;
            bool operator==(const DedupKey& o) const {
                return cmask == o.cmask && vhash == o.vhash;
            }
        };
        struct DedupHash {
            size_t operator()(const DedupKey& k) const {
                return static_cast<size_t>(splitmix64(k.cmask ^ splitmix64(k.vhash)));
            }
        };
        std::unordered_map<DedupKey, size_t, DedupHash> uniq_map;
        uniq_map.reserve(next_cands.size() * 2 + 16);
        std::vector<size_t> kept_idx;
        kept_idx.reserve(next_cands.size());

        for (size_t i = 0; i < next_cands.size(); ++i) {
            DedupKey dk{next_cands[i].covered_mask, next_cands[i].val_set_hash};
            auto it = uniq_map.find(dk);
            if (it == uniq_map.end()) {
                uniq_map.emplace(dk, kept_idx.size());
                kept_idx.push_back(i);
            } else {
                size_t prev_i = kept_idx[it->second];
                if (next_cands[i].dag.size() < next_cands[prev_i].dag.size()) {
                    kept_idx[it->second] = i;
                }
            }
        }

        std::sort(kept_idx.begin(), kept_idx.end(), [&](size_t a, size_t b) {
            return next_cands[a].score < next_cands[b].score;
        });

        const int max_per_mask = std::max(2, cfg.beam_w / 3);
        std::unordered_map<u64, int> mask_cnt;
        std::vector<BeamState> next_beam;
        next_beam.reserve(static_cast<size_t>(cfg.beam_w));
        std::vector<size_t> overflow;

        for (size_t idx : kept_idx) {
            u64 cm = next_cands[idx].covered_mask;
            if (mask_cnt[cm] < max_per_mask) {
                ++mask_cnt[cm];
                next_beam.push_back(std::move(next_cands[idx]));
                if (static_cast<int>(next_beam.size()) >= cfg.beam_w) break;
            } else {
                overflow.push_back(idx);
            }
        }
        for (size_t idx : overflow) {
            if (static_cast<int>(next_beam.size()) >= cfg.beam_w) break;
            next_beam.push_back(std::move(next_cands[idx]));
        }
        beam = std::move(next_beam);
    }

    if (completed.empty() && !beam.empty()) {
        greedy_finish(beam[0]);
    }

    return completed;
}

// ============================================================================
// 10. Exact Tiny BFS (max_target <= 256, n_targets <= 8)
// ============================================================================

static std::vector<Instr> solve_tiny_bfs(const Puzzle& p) {
    std::vector<i64> targets = p.targets;
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
    if (targets.empty() || targets.size() > 8 || targets.back() > 256) return {};

    // Check if already covered
    std::vector<i64> init = p.starting_values;
    std::unordered_set<i64> init_set(init.begin(), init.end());
    bool all_cov = true;
    for (i64 t : targets) if (!init_set.count(t)) all_cov = false;
    if (all_cov) return {};

    const int NT = static_cast<int>(targets.size());
    const uint8_t full_mask = static_cast<uint8_t>((1U << NT) - 1U);
    const i64 cap = std::min<i64>(p.value_limit, 512);

    struct TinyState {
        std::vector<DagNode> dag;
        uint8_t mask = 0;
        u64 hash = 0;
    };

    TinyState root;
    for (i64 v : p.starting_values) {
        root.dag.push_back(DagNode{static_cast<uint64_t>(v), 0, 0, OP_INPUT});
        root.hash ^= splitmix64(static_cast<u64>(v));
        for (int k = 0; k < NT; ++k) if (targets[k] == v) root.mask |= (1U << k);
    }

    std::vector<TinyState> layer = {root};
    std::unordered_set<u64> visited;
    visited.reserve(16384);
    visited.insert(root.hash);

    for (int depth = 1; depth <= 14 && !layer.empty(); ++depth) {
        std::vector<TinyState> next;
        for (const auto& st : layer) {
            const int N = static_cast<int>(st.dag.size());
            std::array<uint8_t, 513> has{};
            for (const auto& dn : st.dag) if (dn.val <= 512) has[dn.val] = 1;

            for (int a = 0; a < N; ++a) {
                i64 va = static_cast<i64>(st.dag[a].val);
                for (int b = a; b < N; ++b) {
                    i64 vb = static_cast<i64>(st.dag[b].val);
                    i64 cands[6];
                    uint8_t ops[6];
                    uint16_t p1s[6], p2s[6];
                    int nc = 0;
                    auto try_push = [&](uint8_t op, int ia, int ib, i64 x, i64 y) {
                        i64 r = 0;
                        if (eval_op_safe(op, x, y, cap, r) && r <= 512 && !has[r]) {
                            cands[nc] = r;
                            ops[nc] = op;
                            p1s[nc] = static_cast<uint16_t>(ia);
                            p2s[nc] = static_cast<uint16_t>(ib);
                            ++nc;
                        }
                    };
                    try_push(OP_ADD, a, b, va, vb);
                    try_push(OP_MUL, a, b, va, vb);
                    if (va > vb) {
                        try_push(OP_SUB, a, b, va, vb);
                        try_push(OP_DIV, a, b, va, vb);
                    } else if (vb > va) {
                        try_push(OP_SUB, b, a, vb, va);
                        try_push(OP_DIV, b, a, vb, va);
                    } else {
                        try_push(OP_DIV, a, a, va, va);
                    }

                    for (int c = 0; c < nc; ++c) {
                        i64 nv = cands[c];
                        u64 nh = st.hash ^ splitmix64(static_cast<u64>(nv));
                        if (!visited.insert(nh).second) continue;
                        TinyState ns = st;
                        ns.dag.push_back(DagNode{static_cast<uint64_t>(nv), p1s[c], p2s[c], ops[c]});
                        ns.hash = nh;
                        for (int k = 0; k < NT; ++k) if (targets[k] == nv) ns.mask |= (1U << k);
                        if (ns.mask == full_mask) {
                            auto sr = schedule_dag_to_48(p, ns.dag, 1);
                            if (sr.valid) return sr.program;
                        }
                        next.push_back(std::move(ns));
                    }
                }
            }
        }
        if (next.size() > 600) {
            std::sort(next.begin(), next.end(), [](const TinyState& a, const TinyState& b) {
                return __builtin_popcount(a.mask) > __builtin_popcount(b.mask);
            });
            next.resize(600);
        }
        layer = std::move(next);
    }
    return {};
}

// ============================================================================
// 11. Top-Level Puzzle Solver
// ============================================================================

struct GlobalOpts {
    int beam_w_override = 0;
    u64 seed = 42;
    bool test_scheduler_mode = false;
    bool debug_stats = false;
};

static std::vector<Instr> solve_puzzle(const Puzzle& p, const GlobalOpts& opts) {
    // Handle trivial already-covered puzzle immediately
    {
        bool all_cov = true;
        for (i64 t : p.targets) {
            bool found = false;
            for (i64 s : p.starting_values) if (s == t) found = true;
            if (!found) {
                all_cov = false;
                break;
            }
        }
        if (all_cov) return {};
    }

    // Deduplicate sorted targets
    std::vector<i64> targets = p.targets;
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());

    // Exact Tiny BFS when applicable
    if (targets.size() <= 8 && targets.back() <= 256) {
        auto tiny_prog = solve_tiny_bfs(p);
        if (!tiny_prog.empty() && verify_program_exact(p, tiny_prog)) {
            return post_cse_dce_program(p, tiny_prog);
        }
    }

    // Per-puzzle workspace
    FactorCache fcache;
    R1HashTable r1_ws;

    u64 pid_hash = opts.seed;
    for (char c : p.id) pid_hash = splitmix64(pid_hash ^ static_cast<u64>(static_cast<unsigned char>(c)));

    // Step 1: Extract hidden atoms & multi-target structure
    auto atoms = extract_atoms(p, fcache);

    // Step 2: Sweep Value-DAG Beam configurations (mix of unbounded V-DAG + live-capped 46/47-reg!)
    int bw_lo = (opts.beam_w_override > 0) ? std::max(6, opts.beam_w_override / 2) : 16;
    int bw_hi = (opts.beam_w_override > 0) ? opts.beam_w_override : 32;
    int warm_k = (bitlen64(targets.back()) >= 44) ? 14 : 6;
    int cap_lo = std::max(16, p.registers - 2);  // 46 for 48-reg machine -> zero-spill!
    int cap_hi = std::max(16, p.registers - 1);  // 47 for 48-reg machine -> zero-spill!

    std::vector<BeamConfig> configs = {
        {bw_lo, 1.15, true,  0,      0,      splitmix64(pid_hash + 1)},  // Unbounded atom-guided
        {bw_lo, 1.25, true,  0,      cap_lo, splitmix64(pid_hash + 2)},  // Live-capped 46 atom-guided
        {bw_hi, 1.20, true,  0,      cap_hi, splitmix64(pid_hash + 3)},  // Wide live-capped 47
        {bw_lo, 1.20, false, 0,      0,      splitmix64(pid_hash + 4)},  // Unbounded pure
        {bw_lo, 1.22, true,  warm_k, cap_lo, splitmix64(pid_hash + 5)},  // Warm-seeded live-capped 46
    };

    const auto start_tp = std::chrono::steady_clock::now();
    const auto soft_deadline = start_tp + std::chrono::milliseconds(9000);

    // Collect top 3 shortest DAGs per config so BOTH unbounded & live-capped DAGs get compiled!
    std::vector<std::vector<DagNode>> all_dags;
    all_dags.reserve(32);

    for (size_t ci = 0; ci < configs.size(); ++ci) {
        auto now = std::chrono::steady_clock::now();
        if (ci >= 4 && !all_dags.empty() && now > soft_deadline) break;
        auto cfg_deadline = now + std::chrono::milliseconds((ci == 2) ? 2200 : 1600);
        auto dags = beam_search_vdag(p, targets, atoms, configs[ci], fcache, r1_ws, cfg_deadline);
        std::sort(dags.begin(), dags.end(),
                  [](const std::vector<DagNode>& a, const std::vector<DagNode>& b) {
                      return a.size() < b.size();
                  });
        int take = std::min<int>(static_cast<int>(dags.size()), 3);
        for (int t = 0; t < take; ++t) all_dags.push_back(std::move(dags[t]));
    }

    // Sort completed DAGs by length ascending, compile up to 12 diverse DAGs
    std::sort(all_dags.begin(), all_dags.end(),
              [](const std::vector<DagNode>& a, const std::vector<DagNode>& b) {
                  return a.size() < b.size();
              });

    std::vector<Instr> best_prog;
    bool has_best = false;
    int compiled_cnt = 0;

    for (size_t i = 0; i < all_dags.size() && compiled_cnt < 12; ++i) {
        if (has_best && all_dags[i].size() - p.starting_values.size() >= best_prog.size()) {
            break;
        }
        auto sr = schedule_dag_to_48(p, all_dags[i], splitmix64(pid_hash + 100 + i));
        if (opts.debug_stats) {
            std::cerr << "[" << p.id << "] dag#" << i
                      << " dag_ops=" << (all_dags[i].size() - p.starting_values.size())
                      << " valid=" << sr.valid
                      << " peak_live=" << sr.peak_live
                      << " spill=" << sr.used_spill
                      << " sched_ops=" << sr.program.size() << "\n";
        }
        if (!sr.valid) continue;
        ++compiled_cnt;
        auto opt_prog = post_cse_dce_program(p, sr.program);
        if (verify_program_exact(p, opt_prog)) {
            if (!has_best || opt_prog.size() < best_prog.size()) {
                best_prog = std::move(opt_prog);
                has_best = true;
            }
        } else if (verify_program_exact(p, sr.program)) {
            if (!has_best || sr.program.size() < best_prog.size()) {
                best_prog = std::move(sr.program);
                has_best = true;
            }
        }
    }

    if (!has_best) {
        best_prog = build_binary_fallback(p);
    }
    return best_prog;
}

// ============================================================================
// 12. Minimal Strict JSONL Parser & Serializer (+ --test-scheduler Mode)
// ============================================================================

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
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char esc = s[pos++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: out.push_back(esc); break;
            }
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
    u64 v = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        v = v * 10ULL + static_cast<u64>(s[pos] - '0');
        ++pos;
    }
    out = neg ? -static_cast<i64>(v) : static_cast<i64>(v);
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

static bool parse_dag_nodes_array(const std::string& s, size_t& pos, std::vector<DagNode>& out) {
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
        i64 val = 0, p1 = 0, p2 = 0;
        std::string op_str;
        if (!parse_i64(s, pos, val)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_i64(s, pos, p1)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_i64(s, pos, p2)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_string(s, pos, op_str)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != ']') return false;

        uint8_t op = OP_INPUT;
        if (op_str == "+") op = OP_ADD;
        else if (op_str == "-") op = OP_SUB;
        else if (op_str == "*") op = OP_MUL;
        else if (op_str == "/") op = OP_DIV;
        out.push_back(DagNode{static_cast<uint64_t>(val), static_cast<uint16_t>(p1),
                              static_cast<uint16_t>(p2), op});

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

static bool parse_puzzle_json(const std::string& line, Puzzle& p, std::vector<DagNode>& opt_dag) {
    size_t pos = 0;
    skip_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos;
    p = Puzzle{};
    opt_dag.clear();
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
        } else if (key == "dag_nodes") {
            if (!parse_dag_nodes_array(line, pos, opt_dag)) return false;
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

static std::string serialize_program_json(const std::vector<Instr>& prog) {
    std::string out;
    out.reserve(prog.size() * 14 + 4);
    out.push_back('[');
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
    out.push_back(']');
    return out;
}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    GlobalOpts opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--beam-w" && i + 1 < argc) {
            opts.beam_w_override = std::atoi(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            opts.seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--test-scheduler") {
            opts.test_scheduler_mode = true;
        } else if (arg == "--debug-stats") {
            opts.debug_stats = true;
        }
    }

    std::vector<Puzzle> puzzles;
    std::vector<std::vector<DagNode>> input_dags;
    std::string line;
    while (std::getline(std::cin, line)) {
        size_t pos = 0;
        skip_ws(line, pos);
        if (pos >= line.size()) continue;
        Puzzle p;
        std::vector<DagNode> dag;
        if (!parse_puzzle_json(line, p, dag)) {
            std::cerr << "Failed to parse JSON line: " << line << "\n";
            return 1;
        }
        puzzles.push_back(std::move(p));
        input_dags.push_back(std::move(dag));
    }

    if (opts.test_scheduler_mode) {
        for (size_t idx = 0; idx < puzzles.size(); ++idx) {
            auto sr = schedule_dag_to_48(puzzles[idx], input_dags[idx], opts.seed + idx);
            std::string out = "{\"id\":\"" + escape_json_str(puzzles[idx].id) +
                              "\",\"valid\":" + (sr.valid ? "true" : "false") +
                              ",\"peak_live\":" + std::to_string(sr.peak_live) +
                              ",\"used_spill\":" + (sr.used_spill ? "true" : "false") +
                              ",\"program\":" + serialize_program_json(sr.program) + "}\n";
            std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
        }
        std::cout.flush();
        return 0;
    }

    const size_t N = puzzles.size();
    std::vector<std::vector<Instr>> results(N);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int64_t idx = 0; idx < static_cast<int64_t>(N); ++idx) {
        results[static_cast<size_t>(idx)] = solve_puzzle(puzzles[static_cast<size_t>(idx)], opts);
    }

    for (size_t idx = 0; idx < N; ++idx) {
        std::string out = "{\"id\":\"" + escape_json_str(puzzles[idx].id) +
                          "\",\"program\":" + serialize_program_json(results[idx]) + "}\n";
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    std::cout.flush();
    return 0;
}
