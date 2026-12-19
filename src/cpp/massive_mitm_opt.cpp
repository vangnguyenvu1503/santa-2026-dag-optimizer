// Shared-Memory Parallel Massive-MITM Optimizer (cpp_massive_mitm)
// Santa 2026 - The Elf Calculator
//
// High-depth architecture flipping OpenMP parallelism INSIDE one puzzle at a time:
//   - All OpenMP threads share ONE read-only 20M-24M+ sorted (val, recipe) SoA table
//     (< 450 MB total process RAM!) via 512 order-preserving buckets + parallel 4-pass
//     16-bit LSD radix sort + in-place deduplication.
//   - Engine 1 (Massive Low-Pressure Value-DAG R2 = R1 op V_lp, up to 20M entries):
//     256 KB L2 blocked Bloom + open-addressing map for V_lp U R1(V_lp), parallel
//     multi-target two-pointer MITM for R2 op R2 (+, -, *) & R2 op R1 with crossing
//     rem in V_lp / R1 / R2 and up to 4 exact-division pre-transforms X = T * d <= vl.
//   - Engine 2 (Zero-Spill 45-Register Massive R3 = R2 op V_45, up to 24M entries):
//     Exact <= 45 live pool registers + 3 physical scratch (s0, s1, s2), 1-scratch
//     reconstruction for ANY x in R3, parallel two-pointer MITM for 5-op R2 op R2,
//     6-op R2 op R3, 7-op R3 op R3, 8-op (R3 op R3) +- V_45, 9-op (R3 op R3) +- R1,
//     (R2 op R3) +- {V_45, R1}, and exact-division pre-transforms — 100% ZERO SPILLS.
//   - Iterative Multi-Round Batch Ruin & Massive-MITM Optimization Loop:
//     Round 0 Full Heavy-Leaf Massive Sweep + Rounds 1..R alternating Locked-Target
//     Batch Unfreezing and Worst-Target-Cluster Ruin with fast V_avail beam fallback,
//     Stage 2.5 Bottleneck Squeezing scheduler, SSA CSE + DCE + algebraic polish,
//     strict global-best monotonicity, deterministic --seed, and exact __int128 verification.
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/massive_mitm_opt.cpp -o bin/massive_mitm_opt.exe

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
    uint8_t op = 0;
    uint8_t i = 0;
    uint8_t j = 0;
    uint8_t d = 0;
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

struct MassiveOpts {
    int rounds = 4;
    double time_per_puzzle = 12.0;
    int r2_massive_cap = 20000000;
    int r3_massive_cap = 24000000;
    int beam_w = 400;
    int num_threads = 0;  // 0 = auto min(omp_get_max_threads(), 16)
    u64 seed = 42ULL;
    bool enable_engine1 = true;
    bool enable_engine2 = true;
    bool enable_beam = true;
    bool skip_tiny = true;
    bool test_roundtrip = false;
    bool debug_stats = false;
};

// ============================================================================
// 1. Core Math, Hashing, Deterministic PRNG & Exact __int128 Self-Verification
// ============================================================================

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
    for (i64 x : v) h = splitmix64(h ^ splitmix64(static_cast<u64>(x)));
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

static inline int popcount128(u128 m) {
    return __builtin_popcountll(static_cast<u64>(m)) +
           __builtin_popcountll(static_cast<u64>(m >> 64));
}

struct FastRng {
    u64 state;
    explicit FastRng(u64 s) : state(s ? s : 0x9e3779b97f4a7c15ULL) {}
    inline u64 next() { return splitmix64(state += 0x9e3779b97f4a7c15ULL); }
    inline int randint(int lo, int hi) {
        if (hi <= lo) return lo;
        return lo + static_cast<int>(next() % static_cast<u64>(hi - lo + 1));
    }
    inline double uniform01() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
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
    int bytes = 2;
    for (size_t k = 0; k < prog.size(); ++k) {
        if (k > 0) bytes += 1;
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

static bool simulate_program_final_regs(const Puzzle& p, const std::vector<Instr>& prog,
                                        std::array<i64, 64>& regs_out,
                                        std::array<bool, 64>& def_out) {
    const int R = p.registers;
    if (R <= 0 || R > 64 || static_cast<int>(p.starting_values.size()) > R) return false;
    regs_out.fill(0);
    def_out.fill(false);
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        regs_out[i] = p.starting_values[i];
        def_out[i] = true;
    }
    for (const Instr& ins : prog) {
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return false;
        if (!def_out[ins.i] || !def_out[ins.j]) return false;
        i64 res = 0;
        if (!eval_op_safe(ins.op, regs_out[ins.i], regs_out[ins.j], p.value_limit, res)) {
            return false;
        }
        regs_out[ins.d] = res;
        def_out[ins.d] = true;
    }
    return true;
}

// ============================================================================
// 2. Program SSA CSE + Backward DCE, Backward Slicing & Program <-> Value-DAG
// ============================================================================

static std::vector<Instr> backward_slice_program_for_targets(const Puzzle& p,
                                                             const std::vector<Instr>& prog,
                                                             const std::vector<i64>& keep_targets) {
    const int R = p.registers;
    const size_t m = prog.size();
    std::array<i64, 64> rval{};
    std::array<bool, 64> rdef{};
    std::array<int, 64> last_writer{};
    last_writer.fill(-1);
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        rval[i] = p.starting_values[i];
        rdef[i] = true;
    }
    std::vector<i64> ks = keep_targets;
    std::sort(ks.begin(), ks.end());
    ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
    std::unordered_set<i64> covered(p.starting_values.begin(), p.starting_values.end());

    std::vector<std::pair<int, int>> parents(m, {-1, -1});
    std::vector<uint8_t> needed(m, 0);
    for (size_t k = 0; k < m; ++k) {
        const Instr& ins = prog[k];
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R || !rdef[ins.i] || !rdef[ins.j]) {
            return prog;
        }
        i64 res = 0;
        if (!eval_op_safe(ins.op, rval[ins.i], rval[ins.j], p.value_limit, res)) return prog;
        parents[k] = {last_writer[ins.i], last_writer[ins.j]};
        rval[ins.d] = res;
        rdef[ins.d] = true;
        last_writer[ins.d] = static_cast<int>(k);
        if (std::binary_search(ks.begin(), ks.end(), res) && !covered.count(res)) {
            covered.insert(res);
            needed[k] = 1;
        }
    }
    for (int k = static_cast<int>(m) - 1; k >= 0; --k) {
        if (!needed[k]) continue;
        if (parents[k].first >= 0) needed[parents[k].first] = 1;
        if (parents[k].second >= 0) needed[parents[k].second] = 1;
    }
    std::vector<Instr> out;
    out.reserve(m);
    for (size_t k = 0; k < m; ++k) {
        if (needed[k]) out.push_back(prog[k]);
    }
    return out;
}

static std::vector<Instr> post_cse_dce_program(const Puzzle& p, const std::vector<Instr>& prog) {
    if (prog.empty()) return prog;
    const int R = p.registers;

    std::vector<i64> targets_sorted = p.targets;
    std::sort(targets_sorted.begin(), targets_sorted.end());
    targets_sorted.erase(std::unique(targets_sorted.begin(), targets_sorted.end()), targets_sorted.end());

    auto run_dce = [&](const std::vector<Instr>& in_prog) -> std::vector<Instr> {
        std::vector<Instr> pruned = backward_slice_program_for_targets(p, in_prog, targets_sorted);
        if (pruned.size() < in_prog.size() && verify_program_exact(p, pruned)) return pruned;
        return in_prog;
    };

    std::vector<Instr> cur = prog;
    for (int iter = 0; iter < 2; ++iter) {
        std::array<i64, 64> rval{};
        std::array<bool, 64> rdef{};
        for (size_t i = 0; i < p.starting_values.size(); ++i) {
            rval[i] = p.starting_values[i];
            rdef[i] = true;
        }
        std::array<int, 64> alias{};
        for (int r = 0; r < R; ++r) alias[r] = r;

        std::vector<Instr> cand;
        cand.reserve(cur.size());
        std::unordered_set<i64> covered(p.starting_values.begin(), p.starting_values.end());

        for (size_t k = 0; k < cur.size(); ++k) {
            Instr ins = cur[k];
            uint8_t ri = static_cast<uint8_t>(alias[ins.i]);
            uint8_t rj = static_cast<uint8_t>(alias[ins.j]);
            i64 res = 0;
            if (!rdef[ri] || !rdef[rj] || !eval_op_safe(ins.op, rval[ri], rval[rj], p.value_limit, res)) {
                cand = cur;
                break;
            }
            int r_exist = -1;
            for (int r = 0; r < R; ++r) {
                if (rdef[r] && rval[r] == res) {
                    r_exist = r;
                    break;
                }
            }
            bool needs_emit = (r_exist == -1) ||
                              (std::binary_search(targets_sorted.begin(), targets_sorted.end(), res) &&
                               !covered.count(res));
            if (!needs_emit) {
                alias[ins.d] = r_exist;
                continue;
            }
            bool conflict = false;
            for (int r = 0; r < R; ++r) {
                if (r != ins.d && alias[r] == ins.d) {
                    conflict = true;
                    break;
                }
            }
            if (conflict) {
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
        if (cand.size() < cur.size() && verify_program_exact(p, cand)) cur = std::move(cand);
        std::vector<Instr> dced = run_dce(cur);
        if (dced.size() < cur.size()) cur = std::move(dced);
        else break;
    }
    return cur;
}

static std::vector<DagNode> prune_and_dedup_dag(const Puzzle& p, const std::vector<DagNode>& raw) {
    const size_t n_sv = p.starting_values.size();
    if (raw.size() < n_sv) return {};

    std::vector<DagNode> dedup;
    dedup.reserve(raw.size());
    std::vector<uint16_t> remap(raw.size(), 0);
    std::unordered_map<uint64_t, uint16_t> val_first;
    val_first.reserve(raw.size() * 2 + 16);

    for (size_t i = 0; i < n_sv; ++i) {
        DagNode dn{static_cast<uint64_t>(p.starting_values[i]), 0, 0, OP_INPUT};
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

    std::vector<uint8_t> needed(dedup.size(), 0);
    for (size_t i = 0; i < n_sv; ++i) needed[i] = 1;
    for (i64 t : p.targets) {
        auto it = val_first.find(static_cast<uint64_t>(t));
        if (it == val_first.end()) return {};
        needed[it->second] = 1;
    }
    for (int i = static_cast<int>(dedup.size()) - 1; i >= static_cast<int>(n_sv); --i) {
        if (!needed[i]) continue;
        needed[dedup[i].p1] = 1;
        needed[dedup[i].p2] = 1;
    }

    std::vector<DagNode> pruned;
    pruned.reserve(dedup.size());
    std::vector<uint16_t> cmap(dedup.size(), 0);
    for (size_t i = 0; i < dedup.size(); ++i) {
        if (!needed[i]) continue;
        cmap[i] = static_cast<uint16_t>(pruned.size());
        DagNode dn = dedup[i];
        if (i >= n_sv) {
            dn.p1 = cmap[dn.p1];
            dn.p2 = cmap[dn.p2];
        }
        pruned.push_back(dn);
    }
    return pruned;
}

static std::vector<DagNode> lift_program_to_dag(const Puzzle& p, const std::vector<Instr>& prog) {
    const int R = p.registers;
    const size_t n_sv = p.starting_values.size();
    if (R <= 0 || R > 64 || static_cast<int>(n_sv) > R) return {};

    std::vector<DagNode> raw;
    raw.reserve(n_sv + prog.size());
    std::array<int, 64> reg_node;
    reg_node.fill(-1);
    std::array<i64, 64> reg_val{};

    for (size_t i = 0; i < n_sv; ++i) {
        raw.push_back(DagNode{static_cast<uint64_t>(p.starting_values[i]), 0, 0, OP_INPUT});
        reg_node[i] = static_cast<int>(i);
        reg_val[i] = p.starting_values[i];
    }

    for (const Instr& ins : prog) {
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return {};
        int n1 = reg_node[ins.i];
        int n2 = reg_node[ins.j];
        if (n1 < 0 || n2 < 0) return {};
        i64 res = 0;
        if (!eval_op_safe(ins.op, reg_val[ins.i], reg_val[ins.j], p.value_limit, res)) return {};
        uint16_t nid = static_cast<uint16_t>(raw.size());
        raw.push_back(DagNode{static_cast<uint64_t>(res), static_cast<uint16_t>(n1),
                              static_cast<uint16_t>(n2), ins.op});
        reg_node[ins.d] = nid;
        reg_val[ins.d] = res;
    }
    return prune_and_dedup_dag(p, raw);
}

// ============================================================================
// 3. 48-Register Scheduler (Stage 1 Fast Path + Stage 2 + Stage 2.5 Squeeze + Spill)
//    + Optional Lazy Register Preservation (for rich V_45 extraction in Engine 2!)
// ============================================================================

struct ScheduleResult {
    bool valid = false;
    std::vector<Instr> program;
    std::vector<int> topo_order;
    int peak_live = 0;
    bool used_spill = false;
};

static int emit_order_no_spill(const Puzzle& p, const std::vector<DagNode>& dag,
                               const std::vector<int>& order,
                               const std::vector<int>& init_rem_consumers,
                               bool preserve_dead_vals,
                               std::vector<Instr>& prog_out) {
    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;

    std::vector<int> rem_c = init_rem_consumers;
    std::vector<int> reg_of(N, -1);
    std::array<int, 64> node_in_reg;
    node_in_reg.fill(-1);
    std::array<bool, 64> reg_ever_used{};
    std::array<int, 64> reg_dead_age{};
    reg_dead_age.fill(-1);

    int live = 0;
    for (int i = 0; i < n_sv; ++i) {
        reg_ever_used[i] = true;
        if (rem_c[i] > 0) {
            reg_of[i] = i;
            node_in_reg[i] = i;
            ++live;
        } else {
            reg_dead_age[i] = 0;
        }
    }
    int peak = live;
    prog_out.clear();
    prog_out.reserve(order.size());

    int tick = 1;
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
            int dst = -1;
            if (preserve_dead_vals) {
                // Prefer never-used register first so final register state holds maximum unique values!
                for (int r = 0; r < R; ++r) {
                    if (!reg_ever_used[r] && node_in_reg[r] == -1) {
                        dst = r;
                        break;
                    }
                }
                if (dst == -1) {
                    // Pick oldest dead register (excluding starting value regs if possible)
                    int best_age = INF_INT;
                    for (int r = 0; r < R; ++r) {
                        if (node_in_reg[r] == -1) {
                            int age = reg_dead_age[r] + (r < n_sv ? 100000 : 0);
                            if (age < best_age) {
                                best_age = age;
                                dst = r;
                            }
                        }
                    }
                }
                if (dst == -1) dst = dead_reg;
            } else {
                dst = dead_reg;
                if (dst == -1) {
                    for (int r = 0; r < R; ++r) {
                        if (node_in_reg[r] == -1) {
                            dst = r;
                            break;
                        }
                    }
                }
            }

            if (dst == -1 || r1 < 0 || r2 < 0) {
                peak = std::max(peak, R + 1);
            } else {
                prog_out.push_back(Instr{dag[u].op, static_cast<uint8_t>(r1),
                                         static_cast<uint8_t>(r2), static_cast<uint8_t>(dst)});
                reg_ever_used[dst] = true;
                if (rem_c[p1] == 0 && r1 >= 0) {
                    node_in_reg[r1] = -1;
                    reg_of[p1] = -1;
                    reg_dead_age[r1] = tick;
                }
                if (p2 != p1 && rem_c[p2] == 0 && r2 >= 0) {
                    node_in_reg[r2] = -1;
                    reg_of[p2] = -1;
                    reg_dead_age[r2] = tick;
                }
                if (rem_c[u] > 0) {
                    reg_of[u] = dst;
                    node_in_reg[dst] = u;
                    reg_dead_age[dst] = INF_INT;
                } else {
                    node_in_reg[dst] = -1;
                    reg_of[u] = -1;
                    reg_dead_age[dst] = tick;
                }
            }
        }
        live = live - freed + (rem_c[u] > 0 ? 1 : 0);
        ++tick;
    }
    return peak;
}

static ScheduleResult schedule_dag_to_48(const Puzzle& p, const std::vector<DagNode>& raw_dag,
                                         u64 rng_seed = 42, bool already_pruned = false,
                                         bool preserve_dead_vals = false) {
    ScheduleResult out;
    std::vector<DagNode> owned;
    const std::vector<DagNode>* dag_ptr = &raw_dag;
    if (!already_pruned) {
        owned = prune_and_dedup_dag(p, raw_dag);
        if (owned.empty()) return out;
        dag_ptr = &owned;
    } else if (raw_dag.empty()) {
        return out;
    }
    const std::vector<DagNode>& dag = *dag_ptr;

    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;
    const int M = N - n_sv;

    if (M == 0) {
        out.valid = verify_program_exact(p, {});
        out.peak_live = 0;
        return out;
    }

    std::vector<std::vector<int>> consumers(N);
    std::vector<int> init_rem_consumers(N, 0);
    for (int u = n_sv; u < N; ++u) {
        int p1 = dag[u].p1, p2 = dag[u].p2;
        consumers[p1].push_back(u);
        ++init_rem_consumers[p1];
        if (p2 != p1) {
            consumers[p2].push_back(u);
            ++init_rem_consumers[p2];
        }
    }

    std::vector<int> ershov(N, 1), cone_sz(N, 0), dist_to_leaf(N, INF_INT);
    for (int u = n_sv; u < N; ++u) {
        int e1 = ershov[dag[u].p1], e2 = ershov[dag[u].p2];
        ershov[u] = (e1 == e2) ? (e1 + 1) : std::max(e1, e2);
        cone_sz[u] = std::min(10000, 1 + cone_sz[dag[u].p1] +
                                         ((dag[u].p2 != dag[u].p1) ? cone_sz[dag[u].p2] : 0));
    }
    for (int u = N - 1; u >= 0; --u) {
        if (init_rem_consumers[u] == 0) dist_to_leaf[u] = 0;
        else {
            int md = INF_INT;
            for (int c : consumers[u]) md = std::min(md, dist_to_leaf[c] + 1);
            dist_to_leaf[u] = md;
        }
    }

    auto build_greedy_order = [&](int mode, FastRng& rng, double noise_scale) -> std::vector<int> {
        std::vector<int> indeg(N, 0), rem_c = init_rem_consumers, ready_age(N, 0), ready;
        ready.reserve(N);
        int live = 0;
        for (int i = 0; i < n_sv; ++i) if (rem_c[i] > 0) ++live;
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
        order.reserve(M);
        int tick = 1;
        while (!ready.empty()) {
            int best_pos = 0;
            double best_key = 1e30;
            for (size_t idx = 0; idx < ready.size(); ++idx) {
                int u = ready[idx];
                int p1 = dag[u].p1, p2 = dag[u].p2;
                int freed = (rem_c[p1] == 1 ? 1 : 0) + ((p2 != p1 && rem_c[p2] == 1) ? 1 : 0);
                int stays = (rem_c[u] > 0 ? 1 : 0);
                int delta = stays - freed;
                int peak_u = live + (freed == 0 ? 1 : 0);
                int min_prem = std::min(rem_c[p1], rem_c[p2]);
                int sum_prem = rem_c[p1] + ((p2 != p1) ? rem_c[p2] : 0);
                int pfan = init_rem_consumers[p1] + ((p2 != p1) ? init_rem_consumers[p2] : 0);

                double key = (peak_u > R) ? (100000.0 * (peak_u - R)) : 0.0;
                if (mode == 0) {
                    key += delta * 1000.0 + min_prem * 14.0 + sum_prem * 2.0 -
                           pfan * 0.4 + rem_c[u] * 1.5;
                } else if (mode == 1) {
                    key += delta * 1200.0 + (rem_c[u] == 0 ? -1600.0 : 0.0) +
                           std::min(dist_to_leaf[u], 16) * 28.0 - ready_age[u] * 1.8 + min_prem * 12.0;
                } else if (mode == 2) {
                    double pr = (live >= R - 8) ? 2200.0 : 450.0;
                    key += delta * pr - ershov[u] * 45.0 + min_prem * 8.0 + rem_c[u];
                } else {
                    double pr = (live >= R - 6) ? 2600.0 : 900.0;
                    key += delta * pr + min_prem * 10.0 + std::min(dist_to_leaf[u], 12) * 6.0 +
                           rem_c[u] * 1.2 + rand_tie[u] * 140.0;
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
            int p1 = dag[u].p1, p2 = dag[u].p2, freed = 0;
            if (--rem_c[p1] == 0) ++freed;
            if (p2 != p1 && --rem_c[p2] == 0) ++freed;
            live = live - freed + (rem_c[u] > 0 ? 1 : 0);
            ++tick;
            for (int v : consumers[u]) {
                if (--indeg[v] == 0) {
                    ready_age[v] = tick;
                    ready.push_back(v);
                }
            }
        }
        return order;
    };

    auto build_dfs_order = [&](bool heavy_first) -> std::vector<int> {
        std::vector<int> roots;
        for (int u = n_sv; u < N; ++u) if (init_rem_consumers[u] == 0) roots.push_back(u);
        std::sort(roots.begin(), roots.end(), [&](int a, int b) {
            if (ershov[a] != ershov[b]) return heavy_first ? (ershov[a] > ershov[b]) : (ershov[a] < ershov[b]);
            return heavy_first ? (cone_sz[a] > cone_sz[b]) : (cone_sz[a] < cone_sz[b]);
        });
        std::vector<uint8_t> vis(N, 0);
        for (int i = 0; i < n_sv; ++i) vis[i] = 1;
        std::vector<int> order;
        order.reserve(M);
        std::vector<std::pair<int, uint8_t>> stk;
        stk.reserve(N);
        auto run_dfs = [&](int start) {
            if (vis[start]) return;
            stk.push_back({start, 0});
            while (!stk.empty()) {
                auto [u, st] = stk.back();
                stk.pop_back();
                if (st == 0) {
                    if (vis[u]) continue;
                    stk.push_back({u, 1});
                    int p1 = dag[u].p1, p2 = dag[u].p2;
                    if (p1 != p2) {
                        bool p1_first = heavy_first ? (ershov[p1] >= ershov[p2]) : (ershov[p1] <= ershov[p2]);
                        if (p1_first) {
                            if (!vis[p2]) stk.push_back({p2, 0});
                            if (!vis[p1]) stk.push_back({p1, 0});
                        } else {
                            if (!vis[p1]) stk.push_back({p1, 0});
                            if (!vis[p2]) stk.push_back({p2, 0});
                        }
                    } else if (!vis[p1]) {
                        stk.push_back({p1, 0});
                    }
                } else if (!vis[u]) {
                    vis[u] = 1;
                    order.push_back(u);
                }
            }
        };
        for (int r : roots) run_dfs(r);
        for (int u = n_sv; u < N; ++u) if (!vis[u]) run_dfs(u);
        return order;
    };

    int best_peak = INF_INT;
    std::vector<int> best_order, pull_order;
    std::vector<Instr> cand_prog;

    auto try_order = [&](const std::vector<int>& ord) -> bool {
        if (static_cast<int>(ord.size()) != M) return false;
        int pk = emit_order_no_spill(p, dag, ord, init_rem_consumers, preserve_dead_vals, cand_prog);
        if (pk < best_peak) {
            best_peak = pk;
            best_order = ord;
        }
        if (pk <= R && verify_program_exact(p, cand_prog)) {
            out.valid = true;
            out.program = std::move(cand_prog);
            out.topo_order = ord;
            out.peak_live = pk;
            out.used_spill = false;
            return true;
        }
        return false;
    };

    FastRng rng(rng_seed ^ splitmix64(static_cast<u64>(N * 131 + p.targets.size())));
    if (try_order(build_greedy_order(0, rng, 0.0))) return out;
    if (try_order(build_dfs_order(true))) return out;
    pull_order = build_greedy_order(1, rng, 0.0);
    if (try_order(pull_order)) return out;
    if (try_order(build_dfs_order(false))) return out;
    if (try_order(build_greedy_order(2, rng, 0.0))) return out;
    {
        std::vector<int> chrono_ord(M);
        std::iota(chrono_ord.begin(), chrono_ord.end(), n_sv);
        if (try_order(chrono_ord)) return out;
    }
    for (int trial = 0; trial < 32; ++trial) {
        double noise = 0.20 + 0.14 * static_cast<double>(trial % 10);
        if (try_order(build_greedy_order(3, rng, noise))) return out;
    }

    // Stage 2.5: Full Bottleneck Live-Range Squeezing Pass (R < best_peak <= R + 12)
    //   Move A (pull last-consumer + <=4-node sub-cone earlier) & Move B (defer opener + <=4-node sub-cone later)
    if (best_peak > R && best_peak <= R + 12 && !best_order.empty()) {
        struct Prof { int peak = INF_INT, peak_cnt = INF_INT, ex_sum = INF_INT; bool ok = false; };
        std::vector<int> rem_tmp(N), pos_tmp(N), peak_at(M), first_use(N), last_use(N), pos_of(N);
        std::vector<uint8_t> in_sub(N, 0);
        auto eval_prof = [&](const std::vector<int>& ord, bool fill) -> Prof {
            Prof pr;
            for (int i = 0; i < N; ++i) {
                rem_tmp[i] = init_rem_consumers[i];
                pos_tmp[i] = (i < n_sv) ? -1 : -2;
            }
            int live = 0;
            for (int i = 0; i < n_sv; ++i) if (rem_tmp[i] > 0) ++live;
            int pk = live, pk_cnt = 0, ex = 0;
            for (int t = 0; t < M; ++t) {
                int u = ord[t], p1 = dag[u].p1, p2 = dag[u].p2;
                if (pos_tmp[p1] == -2 || pos_tmp[p2] == -2) return pr;
                int freed = 0;
                if (--rem_tmp[p1] == 0) ++freed;
                if (p2 != p1 && --rem_tmp[p2] == 0) ++freed;
                int pk_t = live + (freed == 0 ? 1 : 0);
                if (fill) peak_at[t] = pk_t;
                if (pk_t > pk) { pk = pk_t; pk_cnt = 1; }
                else if (pk_t == pk) ++pk_cnt;
                if (pk_t > R) ex += (pk_t - R);
                pos_tmp[u] = t;
                live = live - freed + (init_rem_consumers[u] > 0 ? 1 : 0);
            }
            pr.peak = pk; pr.peak_cnt = pk_cnt; pr.ex_sum = ex; pr.ok = true;
            return pr;
        };
        auto better_prof = [](const Prof& a, const Prof& b) {
            if (!a.ok) return false;
            if (!b.ok) return true;
            if (a.peak != b.peak) return a.peak < b.peak;
            if (a.peak_cnt != b.peak_cnt) return a.peak_cnt < b.peak_cnt;
            return a.ex_sum < b.ex_sum;
        };

        Prof cur_p = eval_prof(best_order, true);
        std::vector<int> cand(M), best_mv(M);
        for (int pass = 0; pass < 180 && cur_p.ok && cur_p.peak > R; ++pass) {
            for (int i = 0; i < n_sv; ++i) pos_of[i] = -1;
            for (int t = 0; t < M; ++t) pos_of[best_order[t]] = t;
            std::fill(first_use.begin(), first_use.end(), INF_INT);
            std::fill(last_use.begin(), last_use.end(), -1);
            for (int t = 0; t < M; ++t) {
                int u = best_order[t], p1 = dag[u].p1, p2 = dag[u].p2;
                first_use[p1] = std::min(first_use[p1], t);
                last_use[p1] = std::max(last_use[p1], t);
                if (p2 != p1) {
                    first_use[p2] = std::min(first_use[p2], t);
                    last_use[p2] = std::max(last_use[p2], t);
                }
            }
            int w_lo = -1, w_hi = -1;
            for (int t = 0; t < M; ++t) {
                if (peak_at[t] == cur_p.peak) {
                    w_lo = t; w_hi = t;
                    while (w_hi + 1 < M && peak_at[w_hi + 1] == cur_p.peak) ++w_hi;
                    break;
                }
            }
            if (w_lo < 0) break;
            Prof bm = cur_p;
            bool imp = false;
            int evals = 0;
            auto test_c = [&]() {
                ++evals;
                Prof cp = eval_prof(cand, false);
                if (better_prof(cp, bm)) { bm = cp; best_mv = cand; imp = true; }
            };
            // Move A: Pull last-consumer (or <= 4-node ancestor sub-cone) earlier
            std::vector<std::pair<int, int>> pulls;
            for (int u = 0; u < N; ++u) {
                if (init_rem_consumers[u] > 0 && pos_of[u] < w_lo && last_use[u] > w_lo) {
                    pulls.push_back({last_use[u] - w_lo, best_order[last_use[u]]});
                }
            }
            std::sort(pulls.begin(), pulls.end());
            int prev_c = -1;
            for (auto [dist, c] : pulls) {
                if (c == prev_c) continue;
                prev_c = c;
                if (evals >= 44 || bm.peak <= R) break;
                int c_pos = pos_of[c];
                int min_pos = std::max(pos_of[dag[c].p1], pos_of[dag[c].p2]) + 1;
                if (min_pos <= w_lo) {
                    cand = best_order;
                    std::rotate(cand.begin() + w_lo, cand.begin() + c_pos, cand.begin() + c_pos + 1);
                    test_c();
                    if (min_pos < w_lo && bm.peak > R && evals < 44) {
                        cand = best_order;
                        std::rotate(cand.begin() + min_pos, cand.begin() + c_pos, cand.begin() + c_pos + 1);
                        test_c();
                    }
                } else if (dist <= 24) {
                    std::vector<int> sub = {c};
                    in_sub[c] = 1;
                    bool ok_sub = true;
                    for (size_t qh = 0; qh < sub.size() && ok_sub; ++qh) {
                        int x = sub[qh];
                        int xp[2] = {dag[x].p1, dag[x].p2};
                        for (int k = 0; k < 2; ++k) {
                            int pr = xp[k];
                            if (pr >= n_sv && pos_of[pr] >= w_lo && !in_sub[pr]) {
                                if (sub.size() >= 4) { ok_sub = false; break; }
                                in_sub[pr] = 1;
                                sub.push_back(pr);
                            }
                        }
                    }
                    if (ok_sub && sub.size() >= 2 && sub.size() <= 4) {
                        std::sort(sub.begin(), sub.end(), [&](int a, int b) { return pos_of[a] < pos_of[b]; });
                        cand.clear();
                        for (int t = 0; t < w_lo; ++t) cand.push_back(best_order[t]);
                        for (int x : sub) cand.push_back(x);
                        for (int t = w_lo; t < M; ++t) if (!in_sub[best_order[t]]) cand.push_back(best_order[t]);
                        test_c();
                    }
                    for (int x : sub) in_sub[x] = 0;
                }
            }
            // Move B: Defer opener / 0-free leaf (or <= 4-node consumer sub-cone) later
            std::vector<std::pair<int, int>> defs;
            for (int t = 0; t <= w_hi; ++t) {
                int v = best_order[t];
                if (init_rem_consumers[v] == 0 && t >= w_lo && w_hi + 1 < M) {
                    defs.push_back({-1000 + t, t});
                } else if (init_rem_consumers[v] > 0 && t < w_lo && first_use[v] > w_lo) {
                    defs.push_back({(first_use[v] > w_hi ? -500 : 0) + (w_lo - t), t});
                }
            }
            std::sort(defs.begin(), defs.end());
            for (auto [pr, vp] : defs) {
                (void)pr;
                if (evals >= 56 || bm.peak <= R) break;
                int v = best_order[vp];
                int max_pos = (init_rem_consumers[v] == 0) ? (M - 1) : (first_use[v] - 1);
                if (max_pos > vp) {
                    int dest = std::min(max_pos, std::max(w_hi, vp + 1));
                    if (dest > vp && dest <= max_pos) {
                        cand = best_order;
                        std::rotate(cand.begin() + vp, cand.begin() + vp + 1, cand.begin() + dest + 1);
                        test_c();
                    }
                    if (max_pos > dest && bm.peak > R && evals < 56) {
                        cand = best_order;
                        std::rotate(cand.begin() + vp, cand.begin() + vp + 1, cand.begin() + max_pos + 1);
                        test_c();
                    }
                } else if (vp < w_lo && first_use[v] <= w_hi) {
                    std::vector<int> sub = {v};
                    in_sub[v] = 1;
                    bool ok_sub = true;
                    for (size_t qh = 0; qh < sub.size() && ok_sub; ++qh) {
                        int x = sub[qh];
                        for (int z : consumers[x]) {
                            if (pos_of[z] <= w_hi && !in_sub[z]) {
                                if (sub.size() >= 4) { ok_sub = false; break; }
                                in_sub[z] = 1;
                                sub.push_back(z);
                            }
                        }
                    }
                    if (ok_sub && sub.size() >= 2 && sub.size() <= 4) {
                        std::sort(sub.begin(), sub.end(), [&](int a, int b) { return pos_of[a] < pos_of[b]; });
                        cand.clear();
                        for (int t = 0; t <= w_hi; ++t) if (!in_sub[best_order[t]]) cand.push_back(best_order[t]);
                        for (int x : sub) cand.push_back(x);
                        for (int t = w_hi + 1; t < M; ++t) cand.push_back(best_order[t]);
                        test_c();
                    }
                    for (int x : sub) in_sub[x] = 0;
                }
            }
            if (!imp) break;
            best_order = best_mv;
            cur_p = eval_prof(best_order, true);
        }
        if (cur_p.ok && cur_p.peak <= R) {
            if (try_order(best_order)) return out;
        }
        best_peak = std::min(best_peak, cur_p.peak);
    }

    // Spill / recompute fallback
    auto run_spill = [&](const std::vector<int>& order) -> std::vector<Instr> {
        if (static_cast<int>(order.size()) != M) return {};
        std::vector<std::vector<int>> use_steps(N);
        for (int step = 0; step < M; ++step) {
            int u = order[step];
            use_steps[dag[u].p1].push_back(step);
            if (dag[u].p2 != dag[u].p1) use_steps[dag[u].p2].push_back(step);
        }
        std::vector<int> use_ptr(N, 0);
        auto next_use = [&](int nd, int st) -> int {
            auto& v = use_steps[nd];
            while (use_ptr[nd] < static_cast<int>(v.size()) && v[use_ptr[nd]] <= st) ++use_ptr[nd];
            return (use_ptr[nd] < static_cast<int>(v.size())) ? v[use_ptr[nd]] : INF_INT;
        };
        std::vector<int> reg_of(N, -1);
        std::array<int, 64> node_in_reg;
        node_in_reg.fill(-1);
        u64 base_pin = 0ULL;
        for (int i = 0; i < n_sv; ++i) {
            if (!use_steps[i].empty()) {
                reg_of[i] = i;
                node_in_reg[i] = i;
                base_pin |= (1ULL << i);
            }
        }
        int ok = 1;
        std::vector<Instr> sp;
        sp.reserve(M + 64);
        auto pick_victim = [&](u64 pin, int st) -> int {
            for (int r = 0; r < R; ++r) if (node_in_reg[r] == -1 && !(pin & (1ULL << r))) return r;
            for (int r = 0; r < R; ++r) {
                if (pin & (1ULL << r)) continue;
                int nd = node_in_reg[r];
                if (nd >= n_sv && next_use(nd, st) == INF_INT) return r;
            }
            int br = -1;
            double bs = 1e30;
            for (int r = 0; r < R; ++r) {
                if (pin & (1ULL << r)) continue;
                int nd = node_in_reg[r];
                if (nd < n_sv) continue;
                double sc = static_cast<double>(cone_sz[nd]) * 500.0 - static_cast<double>(next_use(nd, st)) * 3.0;
                if (sc < bs) { bs = sc; br = r; }
            }
            return br;
        };
        std::function<int(int, u64, int, int)> ensure_reg = [&](int u, u64 pin, int st, int dep) -> int {
            if (!ok) return -1;
            if (reg_of[u] >= 0) return reg_of[u];
            if (u < n_sv || dep > 40 || static_cast<int>(sp.size()) >= MAX_INSTRUCTIONS - 32) {
                ok = 0; return -1;
            }
            int p1 = dag[u].p1, p2 = dag[u].p2;
            int f1 = p1, f2 = p2;
            if (p1 != p2 && ershov[p2] > ershov[p1]) std::swap(f1, f2);
            int rf1 = ensure_reg(f1, pin, st, dep + 1);
            if (rf1 < 0) return -1;
            int rf2 = (f2 != f1) ? ensure_reg(f2, pin | (1ULL << rf1), st, dep + 1) : rf1;
            if (rf2 < 0) return -1;
            int r1 = (f1 == p1) ? rf1 : rf2;
            int r2 = (f1 == p1) ? rf2 : rf1;
            int dst = -1;
            if (!(pin & (1ULL << r1)) && next_use(p1, st) == INF_INT) dst = r1;
            else if (!(pin & (1ULL << r2)) && next_use(p2, st) == INF_INT) dst = r2;
            else {
                dst = pick_victim(pin | (1ULL << r1) | (1ULL << r2), st);
                if (dst < 0) dst = pick_victim(pin, st);
            }
            if (dst < 0) { ok = 0; return -1; }
            sp.push_back(Instr{dag[u].op, static_cast<uint8_t>(r1), static_cast<uint8_t>(r2), static_cast<uint8_t>(dst)});
            int old_nd = node_in_reg[dst];
            if (old_nd >= 0) reg_of[old_nd] = -1;
            node_in_reg[dst] = u;
            reg_of[u] = dst;
            return dst;
        };
        for (int st = 0; st < M && ok; ++st) {
            int u = order[st];
            if (reg_of[u] >= 0) continue;
            int d = ensure_reg(u, base_pin, st, 0);
            if (d < 0) break;
            if (next_use(u, st) == INF_INT) { node_in_reg[d] = -1; reg_of[u] = -1; }
        }
        if (ok && verify_program_exact(p, sp)) return post_cse_dce_program(p, sp);
        return {};
    };

    auto sp = run_spill(best_order);
    if (!sp.empty()) {
        out.valid = true;
        out.program = std::move(sp);
        out.topo_order = best_order;
        out.peak_live = best_peak;
        out.used_spill = true;
    }
    return out;
}

// ============================================================================
// 4. DAG Analysis, Pressure Profile & Algebraic Polish
// ============================================================================

struct DagInfo {
    int n_sv = 0;
    int N = 0;
    std::vector<i64> targets;
    std::vector<int> tnode;
    std::vector<int> node_to_target;
    std::vector<std::vector<int>> consumers;
    std::vector<u128> reach_mask;
    std::vector<int> excl_cost;
    std::vector<int> node_aff_count;
};

static DagInfo analyze_dag(const Puzzle& p, const std::vector<DagNode>& dag) {
    DagInfo info;
    info.n_sv = static_cast<int>(p.starting_values.size());
    info.N = static_cast<int>(dag.size());
    info.consumers.assign(info.N, {});
    info.node_to_target.assign(info.N, -1);

    std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());
    for (i64 t : p.targets) if (!sv_set.count(t)) info.targets.push_back(t);
    std::sort(info.targets.begin(), info.targets.end());
    info.targets.erase(std::unique(info.targets.begin(), info.targets.end()), info.targets.end());

    std::unordered_map<i64, int> val_to_node;
    val_to_node.reserve(info.N * 2 + 16);
    for (int i = 0; i < info.N; ++i) {
        i64 v = static_cast<i64>(dag[i].val);
        if (val_to_node.find(v) == val_to_node.end()) val_to_node[v] = i;
    }

    info.tnode.assign(info.targets.size(), -1);
    for (size_t k = 0; k < info.targets.size(); ++k) {
        auto it = val_to_node.find(info.targets[k]);
        if (it != val_to_node.end()) {
            info.tnode[k] = it->second;
            info.node_to_target[it->second] = static_cast<int>(k);
        }
    }

    for (int u = info.n_sv; u < info.N; ++u) {
        info.consumers[dag[u].p1].push_back(u);
        if (dag[u].p2 != dag[u].p1) info.consumers[dag[u].p2].push_back(u);
    }

    info.reach_mask.assign(info.N, static_cast<u128>(0));
    for (int u = info.N - 1; u >= 0; --u) {
        u128 m = 0;
        int tk = info.node_to_target[u];
        if (tk >= 0 && tk < 128) m |= (static_cast<u128>(1) << tk);
        for (int c : info.consumers[u]) m |= info.reach_mask[c];
        info.reach_mask[u] = m;
    }

    info.node_aff_count.assign(info.N, 0);
    for (int u = 0; u < info.N; ++u) info.node_aff_count[u] = popcount128(info.reach_mask[u]);

    info.excl_cost.assign(info.targets.size(), 0);
    for (size_t k = 0; k < info.targets.size(); ++k) {
        int nd = info.tnode[k];
        if (nd < info.n_sv || k >= 128) continue;
        u128 solo = (static_cast<u128>(1) << k);
        if (info.reach_mask[nd] != solo) {
            info.excl_cost[k] = 0;
            continue;
        }
        int cnt = 0;
        for (int u = info.n_sv; u < info.N; ++u) if (info.reach_mask[u] == solo) ++cnt;
        info.excl_cost[k] = cnt;
    }
    return info;
}

static void drop_nodes_and_prune(const std::vector<DagNode>& dag, const DagInfo& info,
                                 const std::vector<int>& drop_seeds,
                                 std::vector<DagNode>& d_base_out,
                                 std::vector<i64>& missing_targets_out,
                                 std::vector<i64>& kept_targets_out) {
    const int N = static_cast<int>(dag.size());
    const int n_sv = info.n_sv;
    std::vector<uint8_t> dead(N, 0);
    std::vector<int> q;
    q.reserve(N);
    for (int s : drop_seeds) {
        if (s >= n_sv && s < N && !dead[s]) {
            dead[s] = 1;
            q.push_back(s);
        }
    }
    for (size_t h = 0; h < q.size(); ++h) {
        for (int c : info.consumers[q[h]]) {
            if (!dead[c]) {
                dead[c] = 1;
                q.push_back(c);
            }
        }
    }

    missing_targets_out.clear();
    kept_targets_out.clear();
    std::vector<uint8_t> keep(N, 0);
    for (int i = 0; i < n_sv; ++i) keep[i] = 1;
    for (size_t k = 0; k < info.targets.size(); ++k) {
        int nd = info.tnode[k];
        if (nd < 0 || dead[nd]) missing_targets_out.push_back(info.targets[k]);
        else {
            kept_targets_out.push_back(info.targets[k]);
            keep[nd] = 1;
        }
    }
    for (int u = N - 1; u >= n_sv; --u) {
        if (!keep[u]) continue;
        keep[dag[u].p1] = 1;
        keep[dag[u].p2] = 1;
    }

    d_base_out.clear();
    d_base_out.reserve(N);
    std::vector<uint16_t> cmap(N, 0);
    for (int u = 0; u < N; ++u) {
        if (!keep[u]) continue;
        cmap[u] = static_cast<uint16_t>(d_base_out.size());
        DagNode dn = dag[u];
        if (u >= n_sv) {
            dn.p1 = cmap[dn.p1];
            dn.p2 = cmap[dn.p2];
        }
        d_base_out.push_back(dn);
    }
}

struct DagPressureProfile {
    bool valid = false;
    int peak_live = 0;
    std::unordered_map<i64, uint8_t> val_bp;
};

static DagPressureProfile compute_dag_pressure_profile(const Puzzle& p,
                                                       const std::vector<DagNode>& dag,
                                                       const std::vector<int>& topo_order) {
    DagPressureProfile prof;
    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int M = N - n_sv;
    if (N <= n_sv || static_cast<int>(topo_order.size()) != M) return prof;

    std::vector<int> pos_of(N, -1), fanout(N, 0), rem_c(N, 0), last_use(N, -1);
    for (int t = 0; t < M; ++t) {
        int u = topo_order[t];
        if (u < n_sv || u >= N) return prof;
        pos_of[u] = t;
        int p1 = dag[u].p1, p2 = dag[u].p2;
        ++fanout[p1]; ++rem_c[p1]; last_use[p1] = std::max(last_use[p1], t);
        if (p2 != p1) {
            ++fanout[p2]; ++rem_c[p2]; last_use[p2] = std::max(last_use[p2], t);
        }
    }

    int live = 0;
    for (int i = 0; i < n_sv; ++i) if (rem_c[i] > 0) ++live;
    int pk = live;
    std::vector<int> live_at(M, 0);
    for (int t = 0; t < M; ++t) {
        int u = topo_order[t], p1 = dag[u].p1, p2 = dag[u].p2, freed = 0;
        if (--rem_c[p1] == 0) ++freed;
        if (p2 != p1 && --rem_c[p2] == 0) ++freed;
        int pk_t = live + (freed == 0 ? 1 : 0);
        live_at[t] = pk_t;
        pk = std::max(pk, pk_t);
        live = live - freed + (fanout[u] > 0 ? 1 : 0);
    }

    prof.peak_live = pk;
    prof.val_bp.reserve(static_cast<size_t>(N) * 2 + 16);
    const int thresh = std::max(std::max(1, p.registers - 4), pk - 2);
    int w_lo = -1, w_hi = -1;
    if (pk >= thresh) {
        for (int t = 0; t < M; ++t) {
            if (live_at[t] >= thresh) {
                if (w_lo < 0) w_lo = t;
                w_hi = t;
            }
        }
    }
    for (int u = 0; u < N; ++u) {
        uint8_t bp = 0;
        if (w_lo >= 0 && w_hi >= w_lo) {
            int def_t = pos_of[u];
            int lu = last_use[u];
            int end_t = (lu >= 0) ? lu : def_t;
            if (u < n_sv || (def_t <= w_lo && lu >= w_hi) || def_t > w_hi) bp = 0;
            else if (end_t < w_lo) bp = 3;
            else if (end_t < w_hi) bp = 2;
            else bp = 1;
        }
        prof.val_bp[static_cast<i64>(dag[u].val)] = bp;
    }
    prof.valid = true;
    return prof;
}

static std::vector<DagNode> fast_algebraic_dag_polish(const Puzzle& p, const std::vector<DagNode>& dag) {
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int N = static_cast<int>(dag.size());
    if (N <= n_sv + 2) return dag;

    std::vector<DagNode> cur = dag;
    // Look for 1-op shortcuts using earlier nodes (e.g., distributive a*c +- b*c -> (a+-b)*c if (a+-b) exists)
    std::unordered_map<uint64_t, uint16_t> val_idx;
    val_idx.reserve(N * 2 + 16);
    for (int i = 0; i < N; ++i) {
        if (val_idx.find(cur[i].val) == val_idx.end()) val_idx[cur[i].val] = static_cast<uint16_t>(i);
    }

    bool changed = false;
    for (int u = n_sv; u < N; ++u) {
        uint8_t op = cur[u].op;
        if (op != OP_ADD && op != OP_SUB) continue;
        int a = cur[u].p1, b = cur[u].p2;
        if (a < n_sv || b < n_sv) continue;
        if (cur[a].op == OP_MUL && cur[b].op == OP_MUL) {
            int ap[2] = {cur[a].p1, cur[a].p2};
            int bp[2] = {cur[b].p1, cur[b].p2};
            for (int ia = 0; ia < 2; ++ia) {
                for (int ib = 0; ib < 2; ++ib) {
                    if (ap[ia] == bp[ib]) {
                        int c = ap[ia];
                        int x = ap[1 - ia], y = bp[1 - ib];
                        i64 xy = 0;
                        if (eval_op_safe(op, static_cast<i64>(cur[x].val),
                                         static_cast<i64>(cur[y].val), p.value_limit, xy)) {
                            auto it = val_idx.find(static_cast<uint64_t>(xy));
                            if (it != val_idx.end() && it->second < u && c < u) {
                                i64 chk = 0;
                                if (eval_op_safe(OP_MUL, xy, static_cast<i64>(cur[c].val),
                                                 p.value_limit, chk) &&
                                    static_cast<uint64_t>(chk) == cur[u].val) {
                                    cur[u].p1 = it->second;
                                    cur[u].p2 = static_cast<uint16_t>(c);
                                    cur[u].op = OP_MUL;
                                    changed = true;
                                    goto next_u;
                                }
                            }
                        }
                    }
                }
            }
        }
    next_u:;
    }
    if (!changed) return dag;
    auto pr = prune_and_dedup_dag(p, cur);
    return (!pr.empty() && pr.size() < dag.size()) ? pr : dag;
}

// ============================================================================
// 5. Compact Shared-Memory Parallel Table Infrastructure (< 450 MB Peak RAM!)
//    - 512 strictly order-preserving buckets
//    - Parallel bucketed generation + water-filling stratification
//    - Parallel per-bucket 4-pass 16-bit LSD radix sort (with in-place MSD split
//      for giant buckets > 512K so scratch stays <= 6 MB/thread!)
//    - In-place deduplication preferring lowest pressure / highest fanout
//    - 256 KB L2 blocked Bloom + flat open-addressing hash map
// ============================================================================

static constexpr size_t NUM_BUCKETS = 512;

static inline uint32_t val_bucket_512(uint64_t v) {
    if (v < 8ULL) return static_cast<uint32_t>(v);
    int bl = 64 - __builtin_clzll(v);
    uint32_t sub = static_cast<uint32_t>((v >> (bl - 4)) & 7ULL);
    uint32_t b = static_cast<uint32_t>((bl - 4) * 8 + 8) + sub;
    return (b < NUM_BUCKETS) ? b : static_cast<uint32_t>(NUM_BUCKETS - 1);
}

// 3-bit single-word blocked Bloom filter (256 KB for L2 or 64 KB for L1)
struct BlockedBloom {
    std::vector<uint64_t> words;
    size_t mask = 0;

    void init_words(size_t pow2_words) {
        words.assign(pow2_words, 0ULL);
        mask = pow2_words - 1;
    }
    void clear() {
        std::fill(words.begin(), words.end(), 0ULL);
    }
    inline void add(u64 x) {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 18) & mask);
        u64 m = (1ULL << (h & 63ULL)) |
                (1ULL << ((h >> 6) & 63ULL)) |
                (1ULL << ((h >> 12) & 63ULL));
        words[w] |= m;
    }
    inline bool may_have(u64 x) const {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 18) & mask);
        u64 m = (1ULL << (h & 63ULL)) |
                (1ULL << ((h >> 6) & 63ULL)) |
                (1ULL << ((h >> 12) & 63ULL));
        return (words[w] & m) == m;
    }
};

// Epoch-stamped flat open-addressing hash map (val -> uint32_t payload)
struct FlatU64Map {
    struct Slot {
        uint64_t key = 0;
        uint32_t val = 0;
        uint32_t epoch = 0;
    };
    std::vector<Slot> slots;
    size_t mask = 0;
    uint32_t epoch = 1;

    void init(size_t pow2_size) {
        if (slots.size() != pow2_size) {
            slots.assign(pow2_size, Slot{});
            mask = pow2_size - 1;
            epoch = 1;
        }
    }
    void clear() {
        ++epoch;
        if (epoch == 0) {
            for (auto& s : slots) s.epoch = 0;
            epoch = 1;
        }
    }
    inline bool insert_if_absent(uint64_t key, uint32_t val) {
        size_t idx = static_cast<size_t>(splitmix64(key)) & mask;
        while (slots[idx].epoch == epoch) {
            if (slots[idx].key == key) return false;
            idx = (idx + 1) & mask;
        }
        slots[idx] = Slot{key, val, epoch};
        return true;
    }
    inline bool find(uint64_t key, uint32_t& out) const {
        size_t idx = static_cast<size_t>(splitmix64(key)) & mask;
        while (slots[idx].epoch == epoch) {
            if (slots[idx].key == key) {
                out = slots[idx].val;
                return true;
            }
            idx = (idx + 1) & mask;
        }
        return false;
    }
};

static inline void insertion_sort_soa(uint64_t* vals, uint32_t* recs, size_t n) {
    for (size_t i = 1; i < n; ++i) {
        uint64_t kv = vals[i];
        uint32_t kr = recs[i];
        size_t j = i;
        while (j > 0 && vals[j - 1] > kv) {
            vals[j] = vals[j - 1];
            recs[j] = recs[j - 1];
            --j;
        }
        vals[j] = kv;
        recs[j] = kr;
    }
}

static void radix_sort_16bit_soa(uint64_t* vals, uint32_t* recs, size_t n,
                                 std::vector<uint64_t>& tmp_v,
                                 std::vector<uint32_t>& tmp_r,
                                 std::vector<uint32_t>& hist) {
    if (n <= 1) return;
    if (n <= 48) {
        insertion_sort_soa(vals, recs, n);
        return;
    }
    uint64_t v0 = vals[0];
    uint64_t diff = 0;
    for (size_t i = 1; i < n; ++i) diff |= (vals[i] ^ v0);
    if (diff == 0) return;

    if (tmp_v.size() < n) {
        tmp_v.resize(n);
        tmp_r.resize(n);
    }
    if (hist.size() < 65536) hist.resize(65536);

    uint64_t* src_v = vals;
    uint32_t* src_r = recs;
    uint64_t* dst_v = tmp_v.data();
    uint32_t* dst_r = tmp_r.data();

    for (int pass = 0; pass < 4; ++pass) {
        int shift = pass * 16;
        if (((diff >> shift) & 0xFFFFULL) == 0ULL) continue;
        std::memset(hist.data(), 0, 65536 * sizeof(uint32_t));
        for (size_t i = 0; i < n; ++i) {
            ++hist[(src_v[i] >> shift) & 0xFFFFULL];
        }
        uint32_t sum = 0;
        for (size_t b = 0; b < 65536; ++b) {
            uint32_t c = hist[b];
            hist[b] = sum;
            sum += c;
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t pos = hist[(src_v[i] >> shift) & 0xFFFFULL]++;
            dst_v[pos] = src_v[i];
            dst_r[pos] = src_r[i];
        }
        std::swap(src_v, dst_v);
        std::swap(src_r, dst_r);
    }

    if (src_v != vals) {
        std::memcpy(vals, src_v, n * sizeof(uint64_t));
        std::memcpy(recs, src_r, n * sizeof(uint32_t));
    }
}

// In-place American Flag Sort (8-bit MSD) to split giant buckets > 512K with O(1) RAM,
// then call 4-pass 16-bit LSD radix sort on each <= 512K sub-bucket!
static void sort_bucket_bounded_ram(uint64_t* vals, uint32_t* recs, size_t n,
                                    std::vector<uint64_t>& tmp_v,
                                    std::vector<uint32_t>& tmp_r,
                                    std::vector<uint32_t>& hist) {
    static constexpr size_t LSD_MAX = 524288;
    if (n <= LSD_MAX) {
        radix_sort_16bit_soa(vals, recs, n, tmp_v, tmp_r, hist);
        return;
    }
    uint64_t v0 = vals[0], diff = 0;
    for (size_t i = 1; i < n; ++i) diff |= (vals[i] ^ v0);
    if (diff == 0) return;

    int top_bit = 63 - __builtin_clzll(diff);
    int shift = (top_bit >= 7) ? (top_bit - 7) : 0;

    std::array<size_t, 256> cnt{};
    for (size_t i = 0; i < n; ++i) ++cnt[(vals[i] >> shift) & 0xFFULL];
    std::array<size_t, 256> start{}, next_pos{}, end_pos{};
    size_t acc = 0;
    for (size_t b = 0; b < 256; ++b) {
        start[b] = acc;
        next_pos[b] = acc;
        acc += cnt[b];
        end_pos[b] = acc;
    }
    for (size_t b = 0; b < 256; ++b) {
        while (next_pos[b] < end_pos[b]) {
            size_t idx = next_pos[b];
            size_t dst_b = static_cast<size_t>((vals[idx] >> shift) & 0xFFULL);
            if (dst_b == b) {
                ++next_pos[b];
            } else {
                size_t swap_idx = next_pos[dst_b]++;
                std::swap(vals[idx], vals[swap_idx]);
                std::swap(recs[idx], recs[swap_idx]);
            }
        }
    }
    for (size_t b = 0; b < 256; ++b) {
        if (cnt[b] > 1) {
            sort_bucket_bounded_ram(vals + start[b], recs + start[b], cnt[b], tmp_v, tmp_r, hist);
        }
    }
}

struct SharedMassiveWorkspace {
    // Shared reusable SoA table (12 bytes/entry -> 24M entries = 288 MB!)
    std::vector<uint64_t> vals;
    std::vector<uint32_t> recipes;
    size_t table_size = 0;

    // Reusable auxiliary Bloom + Maps (<= 22 MB total)
    BlockedBloom bloom_e1;     // 256 KB L2 blocked Bloom for V_lp U R1(V_lp)
    FlatU64Map map_e1;         // 4 MB (262,144 slots) for V_lp U R1(V_lp)
    BlockedBloom bloom_e2_vr1; // 64 KB L1 blocked Bloom for V_45 U R1(V_45)
    FlatU64Map map_e2_vr1;     // 256 KB (16,384 slots) for V_45 U R1(V_45)
    BlockedBloom bloom_e2_r2;  // 256 KB L2 blocked Bloom for R2(V_45)
    FlatU64Map map_e2_r2;      // 16 MB (1,048,576 slots) for R2(V_45)

    // Reusable per-thread sort scratch (<= 6 MB/thread for <= 8 sort threads -> <= 48 MB)
    static constexpr int MAX_THREADS = 16;
    struct ThreadScratch {
        std::vector<uint64_t> tmp_v;
        std::vector<uint32_t> tmp_r;
        std::vector<uint32_t> hist;
    };
    std::array<ThreadScratch, MAX_THREADS> tscratch;

    void init_capacity(size_t max_entries) {
        vals.reserve(max_entries);
        recipes.reserve(max_entries);
        bloom_e1.init_words(32768);     // 256 KB
        map_e1.init(262144);            // 4 MB
        bloom_e2_vr1.init_words(8192);  // 64 KB
        map_e2_vr1.init(16384);         // 256 KB
        bloom_e2_r2.init_words(32768);  // 256 KB
        map_e2_r2.init(1048576);        // 16 MB
    }

    inline bool binary_search_table(uint64_t target, uint32_t& rec_out) const {
        if (table_size == 0) return false;
        const uint64_t* base = vals.data();
        const uint64_t* it = std::lower_bound(base, base + table_size, target);
        if (it != base + table_size && *it == target) {
            rec_out = recipes[static_cast<size_t>(it - base)];
            return true;
        }
        return false;
    }
};

// Water-filling stratified quotas across 512 order-preserving buckets
static void compute_stratified_quotas(const std::array<size_t, NUM_BUCKETS>& total_cnt,
                                      size_t cap, i64 max_target,
                                      std::array<size_t, NUM_BUCKETS>& quota_out,
                                      std::array<uint32_t, NUM_BUCKETS>& thresh_out) {
    size_t grand = 0;
    for (size_t b = 0; b < NUM_BUCKETS; ++b) grand += total_cnt[b];
    if (grand <= cap) {
        quota_out = total_cnt;
        thresh_out.fill(65536U);
        return;
    }

    const int max_bl = std::max(8, bitlen64(max_target));
    const int half_bl = (max_bl + 1) / 2;
    std::array<double, NUM_BUCKETS> w{};
    for (size_t b = 0; b < NUM_BUCKETS; ++b) {
        if (total_cnt[b] == 0) continue;
        int bl_b = (b < 8) ? 3 : (4 + static_cast<int>((b - 8) / 8));
        if (std::abs(bl_b - half_bl) <= 5) w[b] = 2.0;
        else if (bl_b <= 26 || (bl_b >= max_bl - 6 && bl_b <= max_bl + 1)) w[b] = 1.6;
        else w[b] = 1.0;
    }

    quota_out.fill(0);
    std::array<uint8_t, NUM_BUCKETS> done{};
    size_t rem_cap = cap;
    for (int iter = 0; iter < 6 && rem_cap > 0; ++iter) {
        double sum_w = 0.0;
        for (size_t b = 0; b < NUM_BUCKETS; ++b) {
            if (!done[b] && total_cnt[b] > quota_out[b]) sum_w += w[b];
        }
        if (sum_w <= 0.0) break;
        bool any_capped = false;
        size_t assigned = 0;
        for (size_t b = 0; b < NUM_BUCKETS; ++b) {
            if (done[b] || total_cnt[b] <= quota_out[b]) continue;
            size_t add = static_cast<size_t>(std::floor(static_cast<double>(rem_cap) * (w[b] / sum_w)));
            size_t room = total_cnt[b] - quota_out[b];
            if (add >= room) {
                quota_out[b] = total_cnt[b];
                done[b] = 1;
                assigned += room;
                any_capped = true;
            } else {
                quota_out[b] += add;
                assigned += add;
            }
        }
        rem_cap = (assigned <= rem_cap) ? (rem_cap - assigned) : 0;
        if (!any_capped) break;
    }
    // Distribute any leftover rounding units
    for (size_t b = 0; b < NUM_BUCKETS && rem_cap > 0; ++b) {
        if (total_cnt[b] > quota_out[b]) {
            size_t add = std::min(rem_cap, total_cnt[b] - quota_out[b]);
            quota_out[b] += add;
            rem_cap -= add;
        }
    }

    for (size_t b = 0; b < NUM_BUCKETS; ++b) {
        if (total_cnt[b] == 0 || quota_out[b] >= total_cnt[b]) {
            thresh_out[b] = 65536U;
        } else if (quota_out[b] == 0) {
            thresh_out[b] = 0U;
        } else {
            // Slight 1.03x boost so hash-thinned buckets fill ~100% of their exact slice
            double ratio = (static_cast<double>(quota_out[b]) / static_cast<double>(total_cnt[b])) * 1.03;
            uint32_t th = static_cast<uint32_t>(std::min(65535.0, std::max(1.0, ratio * 65536.0)));
            thresh_out[b] = th;
        }
    }
}

// ============================================================================
// 6. Repair Step Representation & Exact Chain Finalization / Verification
// ============================================================================

struct RepairStep {
    i64 val = 0;
    i64 a = 0;
    i64 b = 0;
    uint8_t op = 0;
};

struct DagChainCand {
    int cost = INF_INT;
    int bp_score = 0;
    std::vector<RepairStep> steps;
};

static int finalize_and_verify_chain(const std::unordered_set<i64>& base_vals,
                                     i64 T, i64 vl,
                                     const std::vector<RepairStep>& raw,
                                     std::vector<RepairStep>& clean_out) {
    clean_out.clear();
    if (base_vals.count(T)) return 0;
    if (raw.empty()) return INF_INT;

    std::unordered_set<i64> have = base_vals;
    have.reserve(base_vals.size() + raw.size() * 2 + 8);
    std::vector<RepairStep> valid_steps;
    valid_steps.reserve(raw.size());

    for (const RepairStep& st : raw) {
        if (have.count(st.val)) continue;
        if (!have.count(st.a) || !have.count(st.b)) return INF_INT;
        i64 chk = 0;
        if (!eval_op_safe(st.op, st.a, st.b, vl, chk) || chk != st.val) return INF_INT;
        have.insert(st.val);
        valid_steps.push_back(st);
        if (st.val == T) break;
    }
    if (!have.count(T)) return INF_INT;

    // Backward DCE on valid_steps to keep only steps needed for T
    std::unordered_set<i64> need;
    need.insert(T);
    std::vector<uint8_t> keep(valid_steps.size(), 0);
    for (int k = static_cast<int>(valid_steps.size()) - 1; k >= 0; --k) {
        if (!need.count(valid_steps[k].val)) continue;
        keep[k] = 1;
        if (!base_vals.count(valid_steps[k].a)) need.insert(valid_steps[k].a);
        if (!base_vals.count(valid_steps[k].b)) need.insert(valid_steps[k].b);
    }
    for (size_t k = 0; k < valid_steps.size(); ++k) {
        if (keep[k]) clean_out.push_back(valid_steps[k]);
    }
    return static_cast<int>(clean_out.size());
}

static bool append_chain_to_dag(const Puzzle& p, std::vector<DagNode>& dag,
                                const std::vector<RepairStep>& steps) {
    std::unordered_map<i64, uint16_t> val_to_id;
    val_to_id.reserve(dag.size() * 2 + steps.size() * 2 + 16);
    for (size_t i = 0; i < dag.size(); ++i) {
        i64 v = static_cast<i64>(dag[i].val);
        if (val_to_id.find(v) == val_to_id.end()) val_to_id[v] = static_cast<uint16_t>(i);
    }
    for (const RepairStep& st : steps) {
        if (val_to_id.count(st.val)) continue;
        auto it1 = val_to_id.find(st.a);
        auto it2 = val_to_id.find(st.b);
        if (it1 == val_to_id.end() || it2 == val_to_id.end()) return false;
        i64 chk = 0;
        if (!eval_op_safe(st.op, st.a, st.b, p.value_limit, chk) || chk != st.val) return false;
        uint16_t p1 = it1->second, p2 = it2->second;
        if ((st.op == OP_ADD || st.op == OP_MUL) && p1 > p2) std::swap(p1, p2);
        uint16_t nid = static_cast<uint16_t>(dag.size());
        dag.push_back(DagNode{static_cast<uint64_t>(st.val), p1, p2, st.op});
        val_to_id[st.val] = nid;
    }
    return true;
}

// ============================================================================
// 7. Engine 1 — Massive Low-Pressure Value-DAG R2 = R1 op V_lp (up to 20M)
// ============================================================================

struct Engine1Context {
    static constexpr size_t MAX_VLP = 160;
    static constexpr size_t MAX_R1 = 120000;

    std::vector<i64> v_vals;
    std::vector<uint8_t> v_bp;
    std::vector<int> v_fanout;
    std::vector<i64> v_sorted;
    std::unordered_set<i64> base_val_set;
    std::unordered_map<i64, uint8_t> base_bp_map;

    std::vector<uint64_t> r1_vals;     // sorted ascending!
    std::vector<uint32_t> r1_recipes;  // (u:8 | v:8<<8 | op:2<<16 | bp:4<<18 | fan:10<<22)

    static inline uint32_t pack_r1(uint8_t u, uint8_t v, uint8_t op, uint8_t bp, uint16_t fan) {
        return static_cast<uint32_t>(u) |
               (static_cast<uint32_t>(v) << 8) |
               (static_cast<uint32_t>(op & 3U) << 16) |
               (static_cast<uint32_t>(bp & 15U) << 18) |
               (static_cast<uint32_t>(std::min<uint16_t>(fan, 1023U)) << 22);
    }
    static inline uint32_t pack_r2(uint32_t r1_idx, uint8_t v_idx, uint8_t op, uint8_t order) {
        return (r1_idx & 0xFFFFFU) |
               (static_cast<uint32_t>(v_idx) << 20) |
               (static_cast<uint32_t>(op & 3U) << 28) |
               (static_cast<uint32_t>(order & 1U) << 30);
    }

    inline int r1_bp(uint32_t r1_idx) const {
        return static_cast<int>((r1_recipes[r1_idx] >> 18) & 15U);
    }
    inline int r1_fan(uint32_t r1_idx) const {
        return static_cast<int>((r1_recipes[r1_idx] >> 22) & 1023U);
    }
    inline int r2_prio(uint32_t rec) const {
        uint32_t r1i = rec & 0xFFFFFU;
        uint8_t vi = static_cast<uint8_t>((rec >> 20) & 0xFFU);
        int bp = r1_bp(r1i) + static_cast<int>(v_bp[vi]);
        int fan = r1_fan(r1i) + v_fanout[vi];
        return bp * 2048 - std::min(fan, 2000);
    }

    void emit_r1(uint32_t r1_idx, std::vector<RepairStep>& out) const {
        uint32_t rec = r1_recipes[r1_idx];
        uint8_t u = static_cast<uint8_t>(rec & 0xFFU);
        uint8_t v = static_cast<uint8_t>((rec >> 8) & 0xFFU);
        uint8_t op = static_cast<uint8_t>((rec >> 16) & 3U);
        out.push_back(RepairStep{static_cast<i64>(r1_vals[r1_idx]), v_vals[u], v_vals[v], op});
    }

    void emit_r2(uint64_t val, uint32_t rec, std::vector<RepairStep>& out) const {
        uint32_t r1i = rec & 0xFFFFFU;
        uint8_t vi = static_cast<uint8_t>((rec >> 20) & 0xFFU);
        uint8_t op = static_cast<uint8_t>((rec >> 28) & 3U);
        uint8_t ord = static_cast<uint8_t>((rec >> 30) & 1U);
        emit_r1(r1i, out);
        i64 r1v = static_cast<i64>(r1_vals[r1i]);
        i64 vv = v_vals[vi];
        if (ord == 0) out.push_back(RepairStep{static_cast<i64>(val), r1v, vv, op});
        else out.push_back(RepairStep{static_cast<i64>(val), vv, r1v, op});
    }

    // Tag in map_e1: bit 31 == 0 -> V_lp (payload = v_idx), bit 31 == 1 -> R1 (payload = r1_idx)
    inline int probe_vr1(const SharedMassiveWorkspace& ws, uint64_t x, uint32_t& tag_out) const {
        if (!ws.bloom_e1.may_have(x)) return -1;
        if (!ws.map_e1.find(x, tag_out)) return -1;
        return (tag_out & 0x80000000U) ? 1 : 0;
    }

    void emit_vr1_tag(uint32_t tag, std::vector<RepairStep>& out) const {
        if (tag & 0x80000000U) emit_r1(tag & 0x7FFFFFFFU, out);
    }

    int chain_bp_score(const std::vector<RepairStep>& steps) const {
        int score = 0;
        std::unordered_set<i64> counted;
        for (const auto& st : steps) {
            if (base_val_set.count(st.a) && counted.insert(st.a).second) {
                auto it = base_bp_map.find(st.a);
                if (it != base_bp_map.end()) score += it->second;
            }
            if (base_val_set.count(st.b) && counted.insert(st.b).second) {
                auto it = base_bp_map.find(st.b);
                if (it != base_bp_map.end()) score += it->second;
            }
        }
        return score;
    }
};

static bool build_engine1_tables(const Puzzle& p, const std::vector<DagNode>& d_base,
                                 const DagPressureProfile* pressure, i64 max_target,
                                 int r2_cap, int num_threads,
                                 SharedMassiveWorkspace& ws, Engine1Context& e1) {
    const int N = static_cast<int>(d_base.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;

    e1.v_vals.clear();
    e1.v_bp.clear();
    e1.v_fanout.clear();
    e1.base_val_set.clear();
    e1.base_bp_map.clear();
    e1.r1_vals.clear();
    e1.r1_recipes.clear();
    ws.table_size = 0;

    std::vector<int> fanout(N, 0);
    for (int u = n_sv; u < N; ++u) {
        ++fanout[d_base[u].p1];
        if (d_base[u].p2 != d_base[u].p1) ++fanout[d_base[u].p2];
    }

    e1.base_val_set.reserve(N * 2 + 16);
    e1.base_bp_map.reserve(N * 2 + 16);
    struct NodeCand {
        int prio;
        int idx;
        uint8_t bp;
        int fan;
        i64 val;
    };
    std::vector<NodeCand> cands;
    cands.reserve(N);
    for (int u = 0; u < N; ++u) {
        i64 v = static_cast<i64>(d_base[u].val);
        uint8_t bp = 0;
        if (u < n_sv) bp = 0;
        else if (pressure && pressure->valid) {
            auto it = pressure->val_bp.find(v);
            bp = (it != pressure->val_bp.end()) ? it->second : 1;
        }
        if (e1.base_val_set.insert(v).second) {
            e1.base_bp_map[v] = bp;
            int bp_prio = (bp == 0) ? 600000 : ((bp == 1) ? 350000 : ((bp == 2) ? 120000 : 0));
            int prio = (u < n_sv) ? 1000000 : (bp_prio + fanout[u] * 256);
            cands.push_back(NodeCand{prio, u, bp, fanout[u], v});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const NodeCand& a, const NodeCand& b) {
        if (a.prio != b.prio) return a.prio > b.prio;
        return a.idx < b.idx;
    });
    const size_t nv = std::min<size_t>(cands.size(), Engine1Context::MAX_VLP);
    e1.v_vals.reserve(nv);
    e1.v_bp.reserve(nv);
    e1.v_fanout.reserve(nv);
    for (size_t i = 0; i < nv; ++i) {
        e1.v_vals.push_back(cands[i].val);
        e1.v_bp.push_back(cands[i].bp);
        e1.v_fanout.push_back(cands[i].fan);
    }
    e1.v_sorted = e1.v_vals;
    std::sort(e1.v_sorted.begin(), e1.v_sorted.end());

    // Build full R1(V_lp) (<= 120,000 entries)
    ws.bloom_e1.clear();
    ws.map_e1.clear();
    for (size_t i = 0; i < nv; ++i) {
        u64 uv = static_cast<u64>(e1.v_vals[i]);
        ws.bloom_e1.add(uv);
        ws.map_e1.insert_if_absent(uv, static_cast<uint32_t>(i));
    }

    struct R1Tmp {
        uint64_t val;
        uint32_t rec;
        int score;
    };
    std::vector<R1Tmp> r1_raw;
    r1_raw.reserve(std::min<size_t>(nv * nv * 3 + 64, 150000));

    auto try_add_r1 = [&](i64 val, uint8_t u, uint8_t v, uint8_t op) {
        uint32_t dummy = 0;
        if (ws.bloom_e1.may_have(static_cast<u64>(val)) && ws.map_e1.find(static_cast<u64>(val), dummy)) {
            return;  // Already in V_lp
        }
        uint8_t bp = static_cast<uint8_t>(std::min<int>(15, e1.v_bp[u] + e1.v_bp[v]));
        uint16_t fan = static_cast<uint16_t>(std::min<int>(1023, e1.v_fanout[u] + e1.v_fanout[v]));
        uint32_t rec = Engine1Context::pack_r1(u, v, op, bp, fan);
        int sc = static_cast<int>(bp) * 2048 - static_cast<int>(fan);
        r1_raw.push_back(R1Tmp{static_cast<uint64_t>(val), rec, sc});
    };

    for (size_t i = 0; i < nv; ++i) {
        i64 a = e1.v_vals[i];
        uint8_t ui = static_cast<uint8_t>(i);
        // Self ops: a+a, a*a, a/a=1
        i64 out = 0;
        if (eval_op_safe(OP_ADD, a, a, vl, out)) try_add_r1(out, ui, ui, OP_ADD);
        if (a > 1 && eval_op_safe(OP_MUL, a, a, vl, out)) try_add_r1(out, ui, ui, OP_MUL);
        if (a > 1) try_add_r1(1, ui, ui, OP_DIV);

        for (size_t j = i + 1; j < nv; ++j) {
            i64 b = e1.v_vals[j];
            uint8_t uj = static_cast<uint8_t>(j);
            if (eval_op_safe(OP_ADD, a, b, vl, out)) try_add_r1(out, ui, uj, OP_ADD);
            if (a > 1 && b > 1 && eval_op_safe(OP_MUL, a, b, vl, out)) try_add_r1(out, ui, uj, OP_MUL);
            if (a > b) try_add_r1(a - b, ui, uj, OP_SUB);
            else if (b > a) try_add_r1(b - a, uj, ui, OP_SUB);
            if (b > 1 && (a % b) == 0) try_add_r1(a / b, ui, uj, OP_DIV);
            if (a > 1 && (b % a) == 0) try_add_r1(b / a, uj, ui, OP_DIV);
        }
    }

    std::sort(r1_raw.begin(), r1_raw.end(), [](const R1Tmp& x, const R1Tmp& y) {
        if (x.val != y.val) return x.val < y.val;
        if (x.score != y.score) return x.score < y.score;
        return x.rec < y.rec;
    });

    // Deduplicate r1_raw first, then stratify uniformly if > MAX_R1 (never truncate large values!)
    size_t r1_u = 0;
    for (size_t k = 0; k < r1_raw.size(); ++k) {
        if (k > 0 && r1_raw[k].val == r1_raw[k - 1].val) continue;
        r1_raw[r1_u++] = r1_raw[k];
    }
    r1_raw.resize(r1_u);

    const size_t keep_r1 = std::min(r1_u, Engine1Context::MAX_R1);
    e1.r1_vals.reserve(keep_r1);
    e1.r1_recipes.reserve(keep_r1);
    for (size_t k = 0; k < keep_r1; ++k) {
        size_t idx = (keep_r1 == r1_u) ? k : ((k * r1_u) / keep_r1);
        uint32_t r1_id = static_cast<uint32_t>(e1.r1_vals.size());
        e1.r1_vals.push_back(r1_raw[idx].val);
        e1.r1_recipes.push_back(r1_raw[idx].rec);
        ws.bloom_e1.add(r1_raw[idx].val);
        ws.map_e1.insert_if_absent(r1_raw[idx].val, 0x80000000U | r1_id);
    }

    const size_t nr1 = e1.r1_vals.size();
    if (nr1 == 0 || nv == 0) return true;

    // Parallel Bucketed Generation of R2 = R1 op V_lp into shared ws.vals / ws.recipes!
    const int T = std::max(1, std::min(num_threads, SharedMassiveWorkspace::MAX_THREADS));
    std::vector<std::array<size_t, NUM_BUCKETS>> t_cnt(T);
    for (int t = 0; t < T; ++t) t_cnt[t].fill(0);

    const i64* v_ptr = e1.v_vals.data();
    const uint64_t* r1_ptr = e1.r1_vals.data();
    const i128 vl128 = static_cast<i128>(vl);

    // Pass 1: Parallel exact count per thread per bucket
#ifdef _OPENMP
#pragma omp parallel num_threads(T)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        size_t lo = (nr1 * static_cast<size_t>(tid)) / static_cast<size_t>(T);
        size_t hi = (nr1 * static_cast<size_t>(tid + 1)) / static_cast<size_t>(T);
        auto& cnt = t_cnt[tid];
        for (size_t ri = lo; ri < hi; ++ri) {
            i64 a = static_cast<i64>(r1_ptr[ri]);
            for (size_t vi = 0; vi < nv; ++vi) {
                i64 b = v_ptr[vi];
                i128 s = static_cast<i128>(a) + static_cast<i128>(b);
                if (s <= vl128) ++cnt[val_bucket_512(static_cast<uint64_t>(s))];
                if (a > b) ++cnt[val_bucket_512(static_cast<uint64_t>(a - b))];
                else if (b > a) ++cnt[val_bucket_512(static_cast<uint64_t>(b - a))];
                if (a > 1 && b > 1) {
                    i128 m = static_cast<i128>(a) * static_cast<i128>(b);
                    if (m <= vl128) ++cnt[val_bucket_512(static_cast<uint64_t>(m))];
                    if ((a % b) == 0) ++cnt[val_bucket_512(static_cast<uint64_t>(a / b))];
                    if ((b % a) == 0) ++cnt[val_bucket_512(static_cast<uint64_t>(b / a))];
                }
            }
        }
    }

    std::array<size_t, NUM_BUCKETS> total_cnt{};
    for (int t = 0; t < T; ++t) {
        for (size_t b = 0; b < NUM_BUCKETS; ++b) total_cnt[b] += t_cnt[t][b];
    }

    std::array<size_t, NUM_BUCKETS> quota{};
    std::array<uint32_t, NUM_BUCKETS> thresh{};
    compute_stratified_quotas(total_cnt, static_cast<size_t>(r2_cap), max_target, quota, thresh);

    // Exact per-thread per-bucket slice offsets
    std::array<size_t, NUM_BUCKETS + 1> b_off{};
    std::vector<std::array<size_t, NUM_BUCKETS>> t_off(T), t_lim(T), t_written(T);
    size_t cur_off = 0;
    for (size_t b = 0; b < NUM_BUCKETS; ++b) {
        b_off[b] = cur_off;
        size_t q = quota[b];
        size_t tc = total_cnt[b];
        size_t rem_q = q;
        for (int t = 0; t < T; ++t) {
            t_off[t][b] = cur_off;
            size_t tq = 0;
            if (tc == 0 || q == 0) tq = 0;
            else if (q == tc) tq = t_cnt[t][b];
            else if (t == T - 1) tq = std::min(rem_q, t_cnt[t][b]);
            else {
                tq = static_cast<size_t>(
                    (static_cast<u128>(q) * static_cast<u128>(t_cnt[t][b])) / static_cast<u128>(tc));
                tq = std::min(tq, rem_q);
            }
            t_lim[t][b] = cur_off + tq;
            t_written[t][b] = 0;
            cur_off += tq;
            rem_q = (tq <= rem_q) ? (rem_q - tq) : 0;
        }
    }
    b_off[NUM_BUCKETS] = cur_off;
    if (cur_off == 0) return true;

    ws.vals.resize(cur_off);
    ws.recipes.resize(cur_off);
    uint64_t* out_v = ws.vals.data();
    uint32_t* out_r = ws.recipes.data();

    // Pass 2: Parallel bucketed fill directly into ws.vals / ws.recipes (L2-buffered per thread!)
#ifdef _OPENMP
#pragma omp parallel num_threads(T)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        size_t lo = (nr1 * static_cast<size_t>(tid)) / static_cast<size_t>(T);
        size_t hi = (nr1 * static_cast<size_t>(tid + 1)) / static_cast<size_t>(T);

        static constexpr size_t BUF_K = 16;
        std::vector<uint64_t> bv(NUM_BUCKETS * BUF_K);
        std::vector<uint32_t> br(NUM_BUCKETS * BUF_K);
        std::array<uint8_t, NUM_BUCKETS> blen{};
        auto pos = t_off[tid];
        const auto& lim = t_lim[tid];

        auto flush_b = [&](uint32_t b) {
            uint8_t n = blen[b];
            if (!n) return;
            size_t p = pos[b];
            std::memcpy(out_v + p, bv.data() + static_cast<size_t>(b) * BUF_K, n * sizeof(uint64_t));
            std::memcpy(out_r + p, br.data() + static_cast<size_t>(b) * BUF_K, n * sizeof(uint32_t));
            pos[b] = p + n;
            blen[b] = 0;
        };

        auto emit_entry = [&](uint64_t v, uint32_t rec) {
            uint32_t b = val_bucket_512(v);
            size_t cur_n = pos[b] + blen[b];
            if (cur_n >= lim[b]) return;
            uint32_t th = thresh[b];
            if (th < 65536U && static_cast<uint32_t>(splitmix64(v) & 0xFFFFULL) >= th) return;
            uint8_t idx = blen[b]++;
            bv[static_cast<size_t>(b) * BUF_K + idx] = v;
            br[static_cast<size_t>(b) * BUF_K + idx] = rec;
            if (blen[b] == BUF_K) flush_b(b);
        };

        for (size_t ri = lo; ri < hi; ++ri) {
            i64 a = static_cast<i64>(r1_ptr[ri]);
            uint32_t r1i = static_cast<uint32_t>(ri);
            for (size_t vi = 0; vi < nv; ++vi) {
                i64 b = v_ptr[vi];
                uint8_t v8 = static_cast<uint8_t>(vi);
                i128 s = static_cast<i128>(a) + static_cast<i128>(b);
                if (s <= vl128) emit_entry(static_cast<uint64_t>(s), Engine1Context::pack_r2(r1i, v8, OP_ADD, 0));
                if (a > b) emit_entry(static_cast<uint64_t>(a - b), Engine1Context::pack_r2(r1i, v8, OP_SUB, 0));
                else if (b > a) emit_entry(static_cast<uint64_t>(b - a), Engine1Context::pack_r2(r1i, v8, OP_SUB, 1));
                if (a > 1 && b > 1) {
                    i128 m = static_cast<i128>(a) * static_cast<i128>(b);
                    if (m <= vl128) emit_entry(static_cast<uint64_t>(m), Engine1Context::pack_r2(r1i, v8, OP_MUL, 0));
                    if ((a % b) == 0) emit_entry(static_cast<uint64_t>(a / b), Engine1Context::pack_r2(r1i, v8, OP_DIV, 0));
                    if ((b % a) == 0) emit_entry(static_cast<uint64_t>(b / a), Engine1Context::pack_r2(r1i, v8, OP_DIV, 1));
                }
            }
        }
        for (uint32_t b = 0; b < NUM_BUCKETS; ++b) {
            flush_b(b);
            t_written[tid][b] = pos[b] - t_off[tid][b];
        }
    }

    // Pass 3: Parallel per-bucket compact-within-bucket + 4-pass 16-bit radix sort + dedup!
    // Cap sort threads at min(T, 8) to keep radix scratch <= 48 MB total.
    const int sort_T = std::min(T, 8);
    std::array<size_t, NUM_BUCKETS> uniq_len{};
    uniq_len.fill(0);

#ifdef _OPENMP
#pragma omp parallel num_threads(sort_T)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        auto& sc = ws.tscratch[tid];
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int bi = 0; bi < static_cast<int>(NUM_BUCKETS); ++bi) {
            size_t b = static_cast<size_t>(bi);
            size_t base = b_off[b];
            size_t n = 0;
            // Compact thread slices inside bucket b if any thinning gap occurred
            for (int t = 0; t < T; ++t) {
                size_t w = t_written[t][b];
                if (w == 0) continue;
                size_t src = t_off[t][b];
                if (src != base + n) {
                    std::memmove(out_v + base + n, out_v + src, w * sizeof(uint64_t));
                    std::memmove(out_r + base + n, out_r + src, w * sizeof(uint32_t));
                }
                n += w;
            }
            if (n == 0) { uniq_len[b] = 0; continue; }
            sort_bucket_bounded_ram(out_v + base, out_r + base, n, sc.tmp_v, sc.tmp_r, sc.hist);

            // Deduplicate adjacent equal values, keeping lowest bp / highest fanout!
            size_t dst = 0;
            uint64_t* bv = out_v + base;
            uint32_t* br = out_r + base;
            for (size_t i = 0; i < n; ) {
                size_t j = i + 1;
                uint32_t best_rec = br[i];
                if (j < n && bv[j] == bv[i]) {
                    int best_p = e1.r2_prio(best_rec);
                    while (j < n && bv[j] == bv[i]) {
                        int p_j = e1.r2_prio(br[j]);
                        if (p_j < best_p || (p_j == best_p && br[j] < best_rec)) {
                            best_p = p_j;
                            best_rec = br[j];
                        }
                        ++j;
                    }
                }
                bv[dst] = bv[i];
                br[dst] = best_rec;
                ++dst;
                i = j;
            }
            uniq_len[b] = dst;
        }
    }

    // Pass 4: Compact buckets into contiguous ws.vals[0..table_size-1]
    size_t total_uniq = 0;
    for (size_t b = 0; b < NUM_BUCKETS; ++b) {
        size_t u = uniq_len[b];
        if (u == 0) continue;
        size_t src = b_off[b];
        if (src != total_uniq) {
            std::memmove(out_v + total_uniq, out_v + src, u * sizeof(uint64_t));
            std::memmove(out_r + total_uniq, out_r + src, u * sizeof(uint32_t));
        }
        total_uniq += u;
    }
    ws.table_size = total_uniq;
    return true;
}

// Parallel Multi-Target Two-Pointer MITM on Shared S_r2 (Engine 1)
static void run_engine1_mitm(const Puzzle& p, const std::vector<i64>& targets,
                             const std::vector<int>& budgets,
                             const SharedMassiveWorkspace& ws, const Engine1Context& e1,
                             int num_threads, int max_div_transforms,
                             std::chrono::steady_clock::time_point deadline,
                             std::vector<std::vector<DagChainCand>>& topk_out) {
    const size_t NT = targets.size();
    const i64 vl = p.value_limit;
    const i128 vl128 = static_cast<i128>(vl);
    const size_t N2 = ws.table_size;
    const uint64_t* S = ws.vals.data();
    const uint32_t* R2 = ws.recipes.data();
    const size_t N1 = e1.r1_vals.size();
    const uint64_t* S1 = e1.r1_vals.data();

    topk_out.assign(NT, {});
    if (NT == 0) return;

    static constexpr size_t K_KEEP = 6;
    auto insert_topk = [&](std::vector<DagChainCand>& vec, int budget, int cost,
                           int bp_sc, std::vector<RepairStep>&& steps) {
        if (cost > budget) return;
        for (const auto& ex : vec) {
            if (ex.cost == cost && ex.steps.size() == steps.size()) {
                bool same = true;
                for (size_t k = 0; k < steps.size(); ++k) {
                    if (ex.steps[k].val != steps[k].val || ex.steps[k].op != steps[k].op) {
                        same = false;
                        break;
                    }
                }
                if (same) return;
            }
        }
        vec.push_back(DagChainCand{cost, bp_sc, std::move(steps)});
        // Keep diverse top K_KEEP = 6: up to 3 lowest-cost + up to 3 lowest-pressure (so high-bp
        // shorter chains never evict a 0-pressure spill-free chain!)
        if (vec.size() > K_KEEP) {
            std::sort(vec.begin(), vec.end(), [](const DagChainCand& a, const DagChainCand& b) {
                if (a.cost != b.cost) return a.cost < b.cost;
                if (a.bp_score != b.bp_score) return a.bp_score < b.bp_score;
                return a.steps.size() < b.steps.size();
            });
            // Keep first 3 by (cost, bp), then sort tail by (bp, cost) and keep best 3
            std::sort(vec.begin() + 3, vec.end(), [](const DagChainCand& a, const DagChainCand& b) {
                if (a.bp_score != b.bp_score) return a.bp_score < b.bp_score;
                if (a.cost != b.cost) return a.cost < b.cost;
                return a.steps.size() < b.steps.size();
            });
            vec.resize(K_KEEP);
        }
        std::sort(vec.begin(), vec.end(), [](const DagChainCand& a, const DagChainCand& b) {
            if (a.cost != b.cost) return a.cost < b.cost;
            if (a.bp_score != b.bp_score) return a.bp_score < b.bp_score;
            if (a.steps.size() != b.steps.size()) return a.steps.size() < b.steps.size();
            for (size_t k = 0; k < a.steps.size(); ++k) {
                if (a.steps[k].val != b.steps[k].val) return a.steps[k].val < b.steps[k].val;
            }
            return false;
        });
    };

    auto commit_raw = [&](std::vector<DagChainCand>& local, i64 T, int budget,
                          const std::vector<RepairStep>& raw) {
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(e1.base_val_set, T, vl, raw, clean);
        if (c <= budget) {
            int bp = e1.chain_bp_score(clean);
            insert_topk(local, budget, c, bp, std::move(clean));
        }
    };

    // Precompute X transforms per target: X = T (d=1) + up to 4 exact-div X = T*d <= vl (2 <= d <= 16)
    struct XForm {
        i64 X;
        i64 d;
        int div_op;
    };
    std::vector<std::vector<XForm>> xforms(NT);
    for (size_t ti = 0; ti < NT; ++ti) {
        i64 T = targets[ti];
        xforms[ti].push_back(XForm{T, 1, 0});
        if (budgets[ti] >= 6) {
            for (i64 d : e1.v_sorted) {
                if (d < 2) continue;
                if (d > 16) break;
                i128 xd = static_cast<i128>(T) * static_cast<i128>(d);
                if (xd > vl128) break;
                xforms[ti].push_back(XForm{static_cast<i64>(xd), d, 1});
                if (static_cast<int>(xforms[ti].size()) >= 1 + max_div_transforms) break;
            }
        }
    }

    // Wave 1 (Fast, deterministic): Direct 0..3-op + R1 op R1 + R2 op R1 (for all X)
    struct FastJob { size_t ti; size_t xi; };
    std::vector<FastJob> fast_jobs;
    for (size_t ti = 0; ti < NT; ++ti) {
        if (budgets[ti] < 0) continue;
        for (size_t xi = 0; xi < xforms[ti].size(); ++xi) {
            fast_jobs.push_back(FastJob{ti, xi});
        }
    }
    std::vector<std::vector<DagChainCand>> fast_res(fast_jobs.size());

    const int T_threads = std::max(1, std::min(num_threads, SharedMassiveWorkspace::MAX_THREADS));

#ifdef _OPENMP
#pragma omp parallel for num_threads(T_threads) schedule(dynamic, 1)
#endif
    for (int64_t ji = 0; ji < static_cast<int64_t>(fast_jobs.size()); ++ji) {
        const auto& job = fast_jobs[static_cast<size_t>(ji)];
        const i64 T = targets[job.ti];
        const int budget = budgets[job.ti];
        const XForm xf = xforms[job.ti][job.xi];
        const i64 X = xf.X;
        const i64 d = xf.d;
        auto& loc = fast_res[static_cast<size_t>(ji)];
        std::vector<RepairStep> raw;
        raw.reserve(10);

        auto finish_x = [&](i64 val_x) {
            if (d > 1) raw.push_back(RepairStep{T, val_x, d, OP_DIV});
            commit_raw(loc, T, budget, raw);
        };

        // 0-op / 1-op: X in V_lp or R1
        uint32_t tag = 0;
        int rc = e1.probe_vr1(ws, static_cast<uint64_t>(X), tag);
        if (rc >= 0 && rc + xf.div_op <= budget) {
            raw.clear();
            e1.emit_vr1_tag(tag, raw);
            finish_x(X);
        }
        // 2-op: X in S_r2
        uint32_t r2rec = 0;
        if (2 + xf.div_op <= budget && ws.binary_search_table(static_cast<uint64_t>(X), r2rec)) {
            raw.clear();
            e1.emit_r2(static_cast<uint64_t>(X), r2rec, raw);
            finish_x(X);
        }
        // 3-op: X +- v in S_r2 or X*v / X/v in S_r2
        if (3 + xf.div_op <= budget && N2 > 0) {
            for (i64 v : e1.v_vals) {
                if (X > v && ws.binary_search_table(static_cast<uint64_t>(X - v), r2rec)) {
                    raw.clear();
                    e1.emit_r2(static_cast<uint64_t>(X - v), r2rec, raw);
                    raw.push_back(RepairStep{X, X - v, v, OP_ADD});
                    finish_x(X);
                }
                if (static_cast<i128>(X) + v <= vl128 &&
                    ws.binary_search_table(static_cast<uint64_t>(X + v), r2rec)) {
                    raw.clear();
                    e1.emit_r2(static_cast<uint64_t>(X + v), r2rec, raw);
                    raw.push_back(RepairStep{X, X + v, v, OP_SUB});
                    finish_x(X);
                }
                if (v > X && ws.binary_search_table(static_cast<uint64_t>(v - X), r2rec)) {
                    raw.clear();
                    e1.emit_r2(static_cast<uint64_t>(v - X), r2rec, raw);
                    raw.push_back(RepairStep{X, v, v - X, OP_SUB});
                    finish_x(X);
                }
                if (v > 1 && (X % v) == 0 && ws.binary_search_table(static_cast<uint64_t>(X / v), r2rec)) {
                    raw.clear();
                    e1.emit_r2(static_cast<uint64_t>(X / v), r2rec, raw);
                    raw.push_back(RepairStep{X, X / v, v, OP_MUL});
                    finish_x(X);
                }
                if (v > 1 && static_cast<i128>(X) * v <= vl128 &&
                    ws.binary_search_table(static_cast<uint64_t>(X * v), r2rec)) {
                    raw.clear();
                    e1.emit_r2(static_cast<uint64_t>(X * v), r2rec, raw);
                    raw.push_back(RepairStep{X, X * v, v, OP_DIV});
                    finish_x(X);
                }
            }
        }

        // Fast R1 op R1 (+, -, *) + crossing rem in V_lp U R1 (3..5 ops!)
        if (N1 > 0 && 3 + xf.div_op <= budget) {
            auto probe_r1r1 = [&](size_t i, size_t j, uint8_t mid_op, i128 mid_v) {
                if (mid_v < 1 || mid_v > vl128) return;
                i64 mv = static_cast<i64>(mid_v);
                if (mv == X) {
                    raw.clear();
                    e1.emit_r1(static_cast<uint32_t>(i), raw);
                    if (j != i) e1.emit_r1(static_cast<uint32_t>(j), raw);
                    raw.push_back(RepairStep{X, static_cast<i64>(S1[i]), static_cast<i64>(S1[j]), mid_op});
                    finish_x(X);
                    return;
                }
                i64 rem = (mv < X) ? (X - mv) : (mv - X);
                uint32_t rtag = 0;
                int c_rem = e1.probe_vr1(ws, static_cast<uint64_t>(rem), rtag);
                if (c_rem >= 0 && 4 + c_rem + xf.div_op <= budget) {
                    raw.clear();
                    e1.emit_r1(static_cast<uint32_t>(i), raw);
                    if (j != i) e1.emit_r1(static_cast<uint32_t>(j), raw);
                    raw.push_back(RepairStep{mv, static_cast<i64>(S1[i]), static_cast<i64>(S1[j]), mid_op});
                    e1.emit_vr1_tag(rtag, raw);
                    raw.push_back(RepairStep{X, mv, rem, (mv < X) ? OP_ADD : OP_SUB});
                    finish_x(X);
                }
            };
            // R1 * R1
            i64 rt = exact_isqrt(X);
            size_t j = N1 - 1;
            for (size_t i = 0; i < N1 && static_cast<i64>(S1[i]) <= rt; ++i) {
                while (j > i && static_cast<i128>(S1[i]) * S1[j] > X) --j;
                probe_r1r1(i, j, OP_MUL, static_cast<i128>(S1[i]) * S1[j]);
                if (j + 1 < N1) probe_r1r1(i, j + 1, OP_MUL, static_cast<i128>(S1[i]) * S1[j + 1]);
            }
            // R1 + R1
            j = N1 - 1;
            for (size_t i = 0; i < N1 && static_cast<i64>(S1[i]) <= X / 2; ++i) {
                while (j > i && static_cast<i128>(S1[i]) + S1[j] > X) --j;
                probe_r1r1(i, j, OP_ADD, static_cast<i128>(S1[i]) + S1[j]);
                if (j + 1 < N1) probe_r1r1(i, j + 1, OP_ADD, static_cast<i128>(S1[i]) + S1[j + 1]);
            }
            // R1 - R1
            j = 0;
            for (size_t i = 0; i < N1 && static_cast<i128>(S1[i]) + X <= vl128; ++i) {
                uint64_t want = S1[i] + static_cast<uint64_t>(X);
                while (j < N1 && S1[j] < want) ++j;
                if (j < N1) probe_r1r1(j, i, OP_SUB, static_cast<i128>(S1[j]) - S1[i]);
                if (j > i + 1) probe_r1r1(j - 1, i, OP_SUB, static_cast<i128>(S1[j - 1]) - S1[i]);
            }
        }

        // Fast R2 op R1 (exact <=4 ops, +V <=5, +R1 <=6, top-32 smallest residuals -> R2 <=7 ops!)
        if (N2 > 0 && N1 > 0 && 4 + xf.div_op <= budget) {
            struct SmallRes {
                i64 rem;
                uint64_t s2_v;
                uint32_t s2_rec;
                uint32_t r1_idx;
                i64 mid_v;
                uint8_t mid_op;
                uint8_t rev_sub;  // 0: s2 op r1, 1: r1 - s2
                uint8_t rem_add;  // 1: mid + rem == X, 0: mid - rem == X
            };
            std::vector<SmallRes> top_res;
            top_res.reserve(64);
            i64 worst_res = INF_INT * 1000000LL;
            const bool want_r2_rem = (7 + xf.div_op <= budget);

            auto consider_r2_r1 = [&](size_t j2, size_t i1, uint8_t mid_op, uint8_t rev_sub, i128 mid_v) {
                if (mid_v < 1 || mid_v > vl128) return;
                i64 mv = static_cast<i64>(mid_v);
                i64 a = rev_sub ? static_cast<i64>(S1[i1]) : static_cast<i64>(S[j2]);
                i64 b = rev_sub ? static_cast<i64>(S[j2]) : static_cast<i64>(S1[i1]);
                if (mv == X) {
                    raw.clear();
                    e1.emit_r2(S[j2], R2[j2], raw);
                    e1.emit_r1(static_cast<uint32_t>(i1), raw);
                    raw.push_back(RepairStep{X, a, b, mid_op});
                    finish_x(X);
                    return;
                }
                i64 rem = (mv < X) ? (X - mv) : (mv - X);
                uint32_t rtag = 0;
                int c_rem = e1.probe_vr1(ws, static_cast<uint64_t>(rem), rtag);
                if (c_rem >= 0 && 5 + c_rem + xf.div_op <= budget) {
                    raw.clear();
                    e1.emit_r2(S[j2], R2[j2], raw);
                    e1.emit_r1(static_cast<uint32_t>(i1), raw);
                    raw.push_back(RepairStep{mv, a, b, mid_op});
                    e1.emit_vr1_tag(rtag, raw);
                    raw.push_back(RepairStep{X, mv, rem, (mv < X) ? OP_ADD : OP_SUB});
                    finish_x(X);
                } else if (want_r2_rem && (top_res.size() < 32 || rem < worst_res)) {
                    top_res.push_back(SmallRes{rem, S[j2], R2[j2], static_cast<uint32_t>(i1),
                                               mv, mid_op, rev_sub, static_cast<uint8_t>(mv < X ? 1 : 0)});
                    if (top_res.size() > 64) {
                        std::nth_element(top_res.begin(), top_res.begin() + 32, top_res.end(),
                                         [](const SmallRes& p, const SmallRes& q) { return p.rem < q.rem; });
                        top_res.resize(32);
                        worst_res = 0;
                        for (const auto& sr : top_res) worst_res = std::max(worst_res, sr.rem);
                    }
                }
            };

            // R2 * R1 (division-free linear walk + 1024-step gallop on S_r2!)
            const u128 X128 = static_cast<u128>(X);
            size_t j = N2 - 1;
            for (size_t i = 0; i < N1; ++i) {
                uint64_t r1v = S1[i];
                if (r1v < 2) continue;
                u128 r1_128 = static_cast<u128>(r1v);
                if (r1_128 > X128) break;
                if (j >= 1024 && r1_128 * S[j - 1024] > X128) {
                    uint64_t q = static_cast<uint64_t>(X) / r1v;
                    j = static_cast<size_t>(std::upper_bound(S, S + j + 1, q) - S);
                    if (j > 0) --j;
                } else {
                    while (j > 0 && r1_128 * S[j] > X128) --j;
                }
                consider_r2_r1(j, i, OP_MUL, 0, static_cast<i128>(S[j]) * r1v);
                if (j + 1 < N2) consider_r2_r1(j + 1, i, OP_MUL, 0, static_cast<i128>(S[j + 1]) * r1v);
            }
            // R2 + R1
            j = N2 - 1;
            for (size_t i = 0; i < N1; ++i) {
                uint64_t r1v = S1[i];
                if (r1v >= static_cast<uint64_t>(X)) break;
                uint64_t want = static_cast<uint64_t>(X) - r1v;
                if (j >= 1024 && S[j - 1024] > want) {
                    j = static_cast<size_t>(std::upper_bound(S, S + j + 1, want) - S);
                    if (j > 0) --j;
                } else {
                    while (j > 0 && S[j] > want) --j;
                }
                consider_r2_r1(j, i, OP_ADD, 0, static_cast<i128>(S[j]) + r1v);
                if (j + 1 < N2) consider_r2_r1(j + 1, i, OP_ADD, 0, static_cast<i128>(S[j + 1]) + r1v);
            }
            // R2 - R1
            j = 0;
            for (size_t i = 0; i < N1; ++i) {
                i128 want128 = static_cast<i128>(X) + S1[i];
                if (want128 > vl128) break;
                uint64_t want = static_cast<uint64_t>(want128);
                if (j + 1024 < N2 && S[j + 1024] < want) {
                    j = static_cast<size_t>(std::lower_bound(S + j, S + N2, want) - S);
                } else {
                    while (j < N2 && S[j] < want) ++j;
                }
                if (j < N2) consider_r2_r1(j, i, OP_SUB, 0, static_cast<i128>(S[j]) - S1[i]);
                if (j > 0 && S[j - 1] > S1[i]) consider_r2_r1(j - 1, i, OP_SUB, 0, static_cast<i128>(S[j - 1]) - S1[i]);
            }
            // R1 - R2
            j = 0;
            for (size_t i = 0; i < N1; ++i) {
                if (S1[i] <= static_cast<uint64_t>(X)) continue;
                uint64_t want = S1[i] - static_cast<uint64_t>(X);
                if (j + 1024 < N2 && S[j + 1024] < want) {
                    j = static_cast<size_t>(std::lower_bound(S + j, S + N2, want) - S);
                } else {
                    while (j < N2 && S[j] < want) ++j;
                }
                if (j < N2 && S1[i] > S[j]) consider_r2_r1(j, i, OP_SUB, 1, static_cast<i128>(S1[i]) - S[j]);
                if (j > 0 && S1[i] > S[j - 1]) consider_r2_r1(j - 1, i, OP_SUB, 1, static_cast<i128>(S1[i]) - S[j - 1]);
            }

            // Probe top 32 smallest residuals in S_r2 via binary search (<= 7 ops!)
            if (want_r2_rem && !top_res.empty()) {
                std::sort(top_res.begin(), top_res.end(),
                          [](const SmallRes& p, const SmallRes& q) { return p.rem < q.rem; });
                size_t lim = std::min<size_t>(top_res.size(), 32);
                for (size_t k = 0; k < lim; ++k) {
                    const auto& sr = top_res[k];
                    uint32_t rem_rec = 0;
                    if (ws.binary_search_table(static_cast<uint64_t>(sr.rem), rem_rec)) {
                        raw.clear();
                        e1.emit_r2(sr.s2_v, sr.s2_rec, raw);
                        e1.emit_r1(sr.r1_idx, raw);
                        i64 a = sr.rev_sub ? static_cast<i64>(S1[sr.r1_idx]) : static_cast<i64>(sr.s2_v);
                        i64 b = sr.rev_sub ? static_cast<i64>(sr.s2_v) : static_cast<i64>(S1[sr.r1_idx]);
                        raw.push_back(RepairStep{sr.mid_v, a, b, sr.mid_op});
                        e1.emit_r2(static_cast<uint64_t>(sr.rem), rem_rec, raw);
                        raw.push_back(RepairStep{X, sr.mid_v, sr.rem, sr.rem_add ? OP_ADD : OP_SUB});
                        finish_x(X);
                    }
                }
            }
        }
    }

    // Deterministic merge of Wave 1
    std::vector<int> cur_best(NT, INF_INT);
    for (size_t ji = 0; ji < fast_jobs.size(); ++ji) {
        size_t ti = fast_jobs[ji].ti;
        for (auto& c : fast_res[ji]) {
            insert_topk(topk_out[ti], budgets[ti], c.cost, c.bp_score, std::move(c.steps));
        }
    }
    for (size_t ti = 0; ti < NT; ++ti) {
        if (!topk_out[ti].empty()) cur_best[ti] = topk_out[ti][0].cost;
    }

    if (N2 == 0 || std::chrono::steady_clock::now() >= deadline) return;

    // Wave 2 (Massive Parallel Shared-Table Two-Pointer R2 op R2):
    // Enqueue (ti, xi, op_kind) only when min possible cost (5 + div_op) <= min(budget, cur_best)
    // Wait: allow equal cost if we don't yet have K_KEEP low-pressure alternatives, else strictly <= cur_best!
    struct MassiveJob {
        size_t ti;
        size_t xi;
        uint8_t op_kind;  // 0: MUL, 1: ADD, 2: SUB
        int eff_budget;
    };
    std::vector<MassiveJob> mjobs;
    for (size_t xi_pass = 0; xi_pass < 5; ++xi_pass) {
        for (size_t ti = 0; ti < NT; ++ti) {
            if (xi_pass >= xforms[ti].size()) continue;
            const auto& xf = xforms[ti][xi_pass];
            int eb = std::min(budgets[ti], cur_best[ti]);
            // Note: shared-R1 dedup can cut 1-2 ops, so allow 5 + div_op <= eb + 1 (at least 4)
            if (4 + xf.div_op > eb) continue;
            // Skip T*d transforms if we already found a <= 5 op chain for T!
            if (xf.div_op > 0 && cur_best[ti] <= 5) continue;
            for (uint8_t opk = 0; opk < 3; ++opk) {
                mjobs.push_back(MassiveJob{ti, xi_pass, opk, eb});
            }
        }
    }
    if (mjobs.empty()) return;

    std::vector<std::vector<DagChainCand>> mres(mjobs.size());

#ifdef _OPENMP
#pragma omp parallel for num_threads(T_threads) schedule(dynamic, 1)
#endif
    for (int64_t ji = 0; ji < static_cast<int64_t>(mjobs.size()); ++ji) {
        if (std::chrono::steady_clock::now() >= deadline) continue;
        const auto& job = mjobs[static_cast<size_t>(ji)];
        const i64 T = targets[job.ti];
        const XForm xf = xforms[job.ti][job.xi];
        const i64 X = xf.X;
        const i64 d = xf.d;
        const int eb = job.eff_budget;
        const bool probe_v = (5 + xf.div_op <= eb + 1);   // 6-op (or 5 with shared R1)
        const bool probe_r1 = (6 + xf.div_op <= eb + 1);  // 7-op (or 6 with shared R1)
        const bool want_r2_rem = (7 + xf.div_op <= eb + 1);  // 8-op (R2 op R2) +- R2 (or 7 with shared R1!)
        auto& loc = mres[static_cast<size_t>(ji)];
        std::vector<RepairStep> raw;
        raw.reserve(14);

        struct SmallR2Res {
            i64 rem;
            size_t ia;
            size_t ib;
            i64 mid_v;
            uint8_t mid_op;
            uint8_t rem_add;
        };
        std::vector<SmallR2Res> top_r2_res;
        if (want_r2_rem) top_r2_res.reserve(128);
        i64 worst_r2_rem = (1LL << 62);

        auto record_hit = [&](size_t ia, size_t ib, uint8_t mid_op, i64 mid_v,
                              bool has_rem, i64 rem_v, uint32_t rem_tag, bool rem_add) {
            raw.clear();
            e1.emit_r2(S[ia], R2[ia], raw);
            if (ib != ia) e1.emit_r2(S[ib], R2[ib], raw);
            raw.push_back(RepairStep{mid_v, static_cast<i64>(S[ia]), static_cast<i64>(S[ib]), mid_op});
            if (has_rem) {
                e1.emit_vr1_tag(rem_tag, raw);
                raw.push_back(RepairStep{X, mid_v, rem_v, rem_add ? OP_ADD : OP_SUB});
            }
            if (d > 1) raw.push_back(RepairStep{T, X, d, OP_DIV});
            commit_raw(loc, T, eb, raw);
        };

        auto check_crossing = [&](size_t ia, size_t ib, uint8_t mid_op, i128 mv128) {
            if (mv128 < 1 || mv128 > vl128) return;
            i64 mv = static_cast<i64>(mv128);
            if (mv == X) {
                record_hit(ia, ib, mid_op, mv, false, 0, 0, false);
                return;
            }
            if (!probe_v) return;
            i64 rem = (mv < X) ? (X - mv) : (mv - X);
            if (ws.bloom_e1.may_have(static_cast<uint64_t>(rem))) {
                uint32_t tag = 0;
                if (ws.map_e1.find(static_cast<uint64_t>(rem), tag)) {
                    bool is_r1 = (tag & 0x80000000U) != 0;
                    if (!is_r1 || probe_r1) {
                        record_hit(ia, ib, mid_op, mv, true, rem, tag, mv < X);
                        return;
                    }
                }
            }
            if (want_r2_rem && (top_r2_res.size() < 64 || rem < worst_r2_rem)) {
                top_r2_res.push_back(SmallR2Res{rem, ia, ib, mv, mid_op, static_cast<uint8_t>(mv < X ? 1 : 0)});
                if (top_r2_res.size() >= 128) {
                    std::nth_element(top_r2_res.begin(), top_r2_res.begin() + 64, top_r2_res.end(),
                                     [](const SmallR2Res& a, const SmallR2Res& b) { return a.rem < b.rem; });
                    top_r2_res.resize(64);
                    worst_r2_rem = 0;
                    for (const auto& sr : top_r2_res) worst_r2_rem = std::max(worst_r2_rem, sr.rem);
                }
            }
        };

        if (job.op_kind == 0) {
            // Multiplicative: X ≈ S[i] * S[j], i <= j (division-free inner loop!)
            const uint64_t rt = static_cast<uint64_t>(exact_isqrt(X));
            const u128 X128 = static_cast<u128>(X);
            const uint64_t smax = S[N2 - 1];
            uint64_t min_si = (smax > 0) ? (static_cast<uint64_t>(X) / smax) : 0ULL;
            if (min_si > 1) --min_si;
            size_t i_start = static_cast<size_t>(std::lower_bound(S, S + N2, min_si) - S);
            size_t j = N2 - 1;
            for (size_t i = i_start; i < N2 && S[i] <= rt; ++i) {
                if ((i & 65535ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                const uint64_t si = S[i];
                if (si < 2) continue;
                const u128 si128 = static_cast<u128>(si);
                if (j > i + 512 && si128 * S[j - 512] > X128) {
                    uint64_t q = static_cast<uint64_t>(X) / si;
                    j = static_cast<size_t>(std::upper_bound(S + i, S + j + 1, q) - S);
                    if (j > i) --j;
                } else {
                    while (j > i && si128 * S[j] > X128) --j;
                }
                check_crossing(i, j, OP_MUL, static_cast<i128>(si) * S[j]);
                if (j + 1 < N2) check_crossing(i, j + 1, OP_MUL, static_cast<i128>(si) * S[j + 1]);
            }
        } else if (job.op_kind == 1) {
            // Additive: X ≈ S[i] + S[j], i <= j
            const uint64_t half_x = static_cast<uint64_t>(X / 2);
            const uint64_t smax = S[N2 - 1];
            if (static_cast<i128>(smax) + smax < X) {
                // Only boundary pair (N2-1, N2-1) can be closest
                check_crossing(N2 - 1, N2 - 1, OP_ADD, static_cast<i128>(smax) + smax);
            } else {
                uint64_t min_si = (static_cast<uint64_t>(X) > smax) ? (static_cast<uint64_t>(X) - smax) : 0ULL;
                size_t i_start = static_cast<size_t>(std::lower_bound(S, S + N2, min_si) - S);
                if (i_start > 0) --i_start;
                size_t j = static_cast<size_t>(std::upper_bound(S, S + N2, static_cast<uint64_t>(X)) - S);
                if (j >= N2) j = N2 - 1;
                for (size_t i = i_start; i < N2 && S[i] <= half_x; ++i) {
                    if ((i & 65535ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                    const uint64_t si = S[i];
                    const uint64_t want = static_cast<uint64_t>(X) - si;
                    if (j > i + 512 && S[j - 512] > want) {
                        j = static_cast<size_t>(std::upper_bound(S + i, S + j + 1, want) - S);
                        if (j > i) --j;
                    } else {
                        while (j > i && S[j] > want) --j;
                    }
                    check_crossing(i, j, OP_ADD, static_cast<i128>(si) + S[j]);
                    if (j + 1 < N2) check_crossing(i, j + 1, OP_ADD, static_cast<i128>(si) + S[j + 1]);
                }
            }
        } else {
            // Subtractive: X ≈ S[j] - S[i], i < j
            if (S[N2 - 1] <= static_cast<uint64_t>(X)) {
                if (S[N2 - 1] > S[0]) {
                    check_crossing(N2 - 1, 0, OP_SUB, static_cast<i128>(S[N2 - 1]) - S[0]);
                }
            } else {
                size_t j = static_cast<size_t>(std::lower_bound(S, S + N2, S[0] + static_cast<uint64_t>(X)) - S);
                for (size_t i = 0; i < N2; ++i) {
                    if ((i & 65535ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                    i128 want128 = static_cast<i128>(S[i]) + X;
                    if (want128 > vl128) break;
                    uint64_t want = static_cast<uint64_t>(want128);
                    if (j + 512 < N2 && S[j + 512] < want) {
                        j = static_cast<size_t>(std::lower_bound(S + j, S + N2, want) - S);
                    } else {
                        while (j < N2 && S[j] < want) ++j;
                    }
                    if (j < N2) check_crossing(j, i, OP_SUB, static_cast<i128>(S[j]) - S[i]);
                    if (j > i + 1) check_crossing(j - 1, i, OP_SUB, static_cast<i128>(S[j - 1]) - S[i]);
                    if (j >= N2) break;
                }
            }
        }

        // Probe top 64 smallest nonzero residuals in S_r2 via binary search (<= 8 ops, or 7 with shared R1!)
        if (want_r2_rem && !top_r2_res.empty()) {
            std::sort(top_r2_res.begin(), top_r2_res.end(),
                      [](const SmallR2Res& a, const SmallR2Res& b) { return a.rem < b.rem; });
            size_t lim = std::min<size_t>(top_r2_res.size(), 64);
            for (size_t k = 0; k < lim; ++k) {
                const auto& sr = top_r2_res[k];
                uint32_t rem_rec = 0;
                if (ws.binary_search_table(static_cast<uint64_t>(sr.rem), rem_rec)) {
                    raw.clear();
                    e1.emit_r2(S[sr.ia], R2[sr.ia], raw);
                    if (sr.ib != sr.ia) e1.emit_r2(S[sr.ib], R2[sr.ib], raw);
                    raw.push_back(RepairStep{sr.mid_v, static_cast<i64>(S[sr.ia]), static_cast<i64>(S[sr.ib]), sr.mid_op});
                    e1.emit_r2(static_cast<uint64_t>(sr.rem), rem_rec, raw);
                    raw.push_back(RepairStep{X, sr.mid_v, sr.rem, sr.rem_add ? OP_ADD : OP_SUB});
                    if (d > 1) raw.push_back(RepairStep{T, X, d, OP_DIV});
                    commit_raw(loc, T, eb, raw);
                }
            }
        }
    }

    // Deterministic merge of Wave 2
    for (size_t ji = 0; ji < mjobs.size(); ++ji) {
        size_t ti = mjobs[ji].ti;
        for (auto& c : mres[ji]) {
            insert_topk(topk_out[ti], budgets[ti], c.cost, c.bp_score, std::move(c.steps));
        }
    }
}

// ============================================================================
// 8. Engine 2 — Zero-Spill 45-Register Massive R3 = R2 op V_45 (up to 24M)
//    100% ZERO-SPILL GUARANTEED: uses ONLY <= 45 live pool regs + 3 scratch!
// ============================================================================

struct Engine2Cand {
    int cost = INF_INT;
    std::vector<Instr> instrs;       // Exact physical-register instructions using V_45 + {s0, s1, s2}
    std::vector<RepairStep> steps;   // Exact value-level steps (for remapping onto P_minus_W or DAG!)
    uint8_t out_reg = 0;
};

struct Engine2Context {
    static constexpr size_t MAX_V45 = 45;
    static constexpr size_t MAX_R1 = 8192;
    static constexpr size_t MAX_R2 = 700000;

    std::vector<i64> v_vals;
    std::vector<uint8_t> v_regs;
    std::vector<i64> v_sorted;
    std::vector<uint8_t> v_sorted_idx;
    std::array<uint8_t, 3> scratch{};  // s0, s1, s2
    std::vector<uint8_t> unused_regs;  // optional free regs for zero-waste promotion

    std::vector<uint64_t> r1_vals;     // <= 4,096
    std::vector<uint32_t> r1_recipes;  // v0:6 | v1:6<<6 | op:2<<12
    std::vector<uint64_t> r2_vals;     // <= 524,288 sorted ascending!
    std::vector<uint32_t> r2_recipes;  // r1_idx:12 | v_idx:6<<12 | op:2<<18 | ord:1<<20

    static inline uint32_t pack_r1(uint8_t v0, uint8_t v1, uint8_t op) {
        return static_cast<uint32_t>(v0 & 63U) |
               (static_cast<uint32_t>(v1 & 63U) << 6) |
               (static_cast<uint32_t>(op & 3U) << 12);
    }
    static inline uint32_t pack_r2(uint32_t r1_idx, uint8_t v_idx, uint8_t op, uint8_t ord) {
        return (r1_idx & 0x1FFFU) |
               (static_cast<uint32_t>(v_idx & 63U) << 13) |
               (static_cast<uint32_t>(op & 3U) << 19) |
               (static_cast<uint32_t>(ord & 1U) << 21);
    }
    static inline uint32_t pack_r3(uint32_t r2_idx, uint8_t v_idx, uint8_t op, uint8_t ord) {
        return (r2_idx & 0xFFFFFU) |
               (static_cast<uint32_t>(v_idx & 63U) << 20) |
               (static_cast<uint32_t>(op & 3U) << 26) |
               (static_cast<uint32_t>(ord & 1U) << 28);
    }

    // 1-scratch exact reconstruction for R1, R2, R3 (NEVER writes any register in V_45!)
    void emit_r1(uint32_t r1_idx, uint8_t dst, std::vector<Instr>& ins, std::vector<RepairStep>& st) const {
        uint32_t rec = r1_recipes[r1_idx];
        uint8_t v0 = static_cast<uint8_t>(rec & 63U);
        uint8_t v1 = static_cast<uint8_t>((rec >> 6) & 63U);
        uint8_t op = static_cast<uint8_t>((rec >> 12) & 3U);
        ins.push_back(Instr{op, v_regs[v0], v_regs[v1], dst});
        st.push_back(RepairStep{static_cast<i64>(r1_vals[r1_idx]), v_vals[v0], v_vals[v1], op});
    }

    void emit_r2(uint32_t r2_idx, uint8_t dst, std::vector<Instr>& ins, std::vector<RepairStep>& st) const {
        uint32_t rec = r2_recipes[r2_idx];
        uint32_t r1i = rec & 0x1FFFU;
        uint8_t vi = static_cast<uint8_t>((rec >> 13) & 63U);
        uint8_t op = static_cast<uint8_t>((rec >> 19) & 3U);
        uint8_t ord = static_cast<uint8_t>((rec >> 21) & 1U);
        emit_r1(r1i, dst, ins, st);
        i64 r1v = static_cast<i64>(r1_vals[r1i]);
        i64 vv = v_vals[vi];
        if (ord == 0) {
            ins.push_back(Instr{op, dst, v_regs[vi], dst});
            st.push_back(RepairStep{static_cast<i64>(r2_vals[r2_idx]), r1v, vv, op});
        } else {
            ins.push_back(Instr{op, v_regs[vi], dst, dst});
            st.push_back(RepairStep{static_cast<i64>(r2_vals[r2_idx]), vv, r1v, op});
        }
    }

    void emit_r3(uint64_t val, uint32_t r3_rec, uint8_t dst,
                 std::vector<Instr>& ins, std::vector<RepairStep>& st) const {
        uint32_t r2i = r3_rec & 0xFFFFFU;
        uint8_t vi = static_cast<uint8_t>((r3_rec >> 20) & 63U);
        uint8_t op = static_cast<uint8_t>((r3_rec >> 26) & 3U);
        uint8_t ord = static_cast<uint8_t>((r3_rec >> 28) & 1U);
        emit_r2(r2i, dst, ins, st);
        i64 r2v = static_cast<i64>(r2_vals[r2i]);
        i64 vv = v_vals[vi];
        if (ord == 0) {
            ins.push_back(Instr{op, dst, v_regs[vi], dst});
            st.push_back(RepairStep{static_cast<i64>(val), r2v, vv, op});
        } else {
            ins.push_back(Instr{op, v_regs[vi], dst, dst});
            st.push_back(RepairStep{static_cast<i64>(val), vv, r2v, op});
        }
    }

    inline int probe_vr1(const SharedMassiveWorkspace& ws, uint64_t x, uint32_t& tag_out) const {
        if (!ws.bloom_e2_vr1.may_have(x)) return -1;
        if (!ws.map_e2_vr1.find(x, tag_out)) return -1;
        return (tag_out & 0x80000000U) ? 1 : 0;
    }

    inline bool probe_r2(const SharedMassiveWorkspace& ws, uint64_t x, uint32_t& r2_idx_out) const {
        if (!ws.bloom_e2_r2.may_have(x)) return false;
        return ws.map_e2_r2.find(x, r2_idx_out);
    }

    bool verify_zero_spill_cand(const Puzzle& p, i64 T, const std::vector<Instr>& seq) const {
        const int R = p.registers;
        std::array<i64, 64> regs{};
        std::array<bool, 64> def{};
        std::array<bool, 64> is_pool{};
        for (size_t i = 0; i < v_vals.size(); ++i) {
            regs[v_regs[i]] = v_vals[i];
            def[v_regs[i]] = true;
            is_pool[v_regs[i]] = true;
        }
        bool hit_T = false;
        for (size_t i = 0; i < v_vals.size(); ++i) if (v_vals[i] == T) hit_T = true;
        for (const Instr& ins : seq) {
            if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return false;
            if (!def[ins.i] || !def[ins.j]) return false;
            if (is_pool[ins.d]) return false;  // STRICT ZERO-SPILL: NEVER touch V_45!
            i64 res = 0;
            if (!eval_op_safe(ins.op, regs[ins.i], regs[ins.j], p.value_limit, res)) return false;
            regs[ins.d] = res;
            def[ins.d] = true;
            if (res == T) hit_T = true;
        }
        return hit_T;
    }
};

static bool extract_v45_from_program(const Puzzle& p, const std::vector<Instr>& p_base,
                                     Engine2Context& e2) {
    const int R = p.registers;
    if (R < 4) return false;
    std::array<i64, 64> regs{};
    std::array<bool, 64> def{};
    if (!simulate_program_final_regs(p, p_base, regs, def)) return false;

    e2.v_vals.clear();
    e2.v_regs.clear();
    e2.unused_regs.clear();

    // Separate undefined regs, duplicate-value regs, and unique defined regs
    std::vector<uint8_t> free_regs;
    std::vector<std::pair<i64, uint8_t>> uniq_regs;
    std::unordered_set<i64> seen;
    for (int r = 0; r < R; ++r) {
        if (!def[r]) {
            free_regs.push_back(static_cast<uint8_t>(r));
        } else if (!seen.insert(regs[r]).second) {
            free_regs.push_back(static_cast<uint8_t>(r));
        } else {
            uniq_regs.push_back({regs[r], static_cast<uint8_t>(r)});
        }
    }

    // Reserve exactly 3 physical scratch registers s0, s1, s2!
    const size_t max_pool = static_cast<size_t>(std::min<int>(Engine2Context::MAX_V45, R - 3));
    if (uniq_regs.size() > max_pool) {
        // Keep starting values & diverse smaller/medium values; move least-useful regs to scratch
        std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());
        std::sort(uniq_regs.begin(), uniq_regs.end(), [&](const auto& a, const auto& b) {
            bool sa = sv_set.count(a.first) != 0;
            bool sb = sv_set.count(b.first) != 0;
            if (sa != sb) return sa > sb;
            // Prefer smaller & medium values over huge leaf targets
            int ba = bitlen64(a.first), bb = bitlen64(b.first);
            int pa = (ba <= 28) ? 0 : 1;
            int pb = (bb <= 28) ? 0 : 1;
            if (pa != pb) return pa < pb;
            return a.first < b.first;
        });
        while (uniq_regs.size() > max_pool) {
            free_regs.push_back(uniq_regs.back().second);
            uniq_regs.pop_back();
        }
    }
    if (free_regs.size() < 3) return false;

    e2.scratch[0] = free_regs[0];
    e2.scratch[1] = free_regs[1];
    e2.scratch[2] = free_regs[2];
    for (size_t k = 3; k < free_regs.size(); ++k) e2.unused_regs.push_back(free_regs[k]);

    std::sort(uniq_regs.begin(), uniq_regs.end());
    for (const auto& pr : uniq_regs) {
        e2.v_vals.push_back(pr.first);
        e2.v_regs.push_back(pr.second);
    }
    e2.v_sorted = e2.v_vals;
    e2.v_sorted_idx.resize(e2.v_vals.size());
    std::iota(e2.v_sorted_idx.begin(), e2.v_sorted_idx.end(), 0);
    return !e2.v_vals.empty();
}

static bool build_engine2_tables(const Puzzle& p, const std::vector<Instr>& p_base,
                                 i64 max_target, int r3_cap, int num_threads,
                                 SharedMassiveWorkspace& ws, Engine2Context& e2) {
    if (!extract_v45_from_program(p, p_base, e2)) return false;

    const i64 vl = p.value_limit;
    const i128 vl128 = static_cast<i128>(vl);
    const size_t nv = e2.v_vals.size();

    e2.r1_vals.clear();
    e2.r1_recipes.clear();
    e2.r2_vals.clear();
    e2.r2_recipes.clear();
    ws.table_size = 0;

    ws.bloom_e2_vr1.clear();
    ws.map_e2_vr1.clear();
    for (size_t i = 0; i < nv; ++i) {
        u64 uv = static_cast<u64>(e2.v_vals[i]);
        ws.bloom_e2_vr1.add(uv);
        ws.map_e2_vr1.insert_if_absent(uv, static_cast<uint32_t>(i));
    }

    // 1. Build exact R1(V_45) (<= 4,096 unique entries)
    std::vector<std::pair<uint64_t, uint32_t>> r1_raw;
    r1_raw.reserve(nv * nv * 3 + 32);
    auto add_r1 = [&](i64 val, uint8_t i, uint8_t j, uint8_t op) {
        uint32_t dummy = 0;
        if (ws.bloom_e2_vr1.may_have(static_cast<u64>(val)) &&
            ws.map_e2_vr1.find(static_cast<u64>(val), dummy)) {
            return;
        }
        r1_raw.push_back({static_cast<uint64_t>(val), Engine2Context::pack_r1(i, j, op)});
    };
    for (size_t i = 0; i < nv; ++i) {
        i64 a = e2.v_vals[i], out = 0;
        uint8_t ui = static_cast<uint8_t>(i);
        if (eval_op_safe(OP_ADD, a, a, vl, out)) add_r1(out, ui, ui, OP_ADD);
        if (a > 1 && eval_op_safe(OP_MUL, a, a, vl, out)) add_r1(out, ui, ui, OP_MUL);
        if (a > 1) add_r1(1, ui, ui, OP_DIV);
        for (size_t j = i + 1; j < nv; ++j) {
            i64 b = e2.v_vals[j];
            uint8_t uj = static_cast<uint8_t>(j);
            if (eval_op_safe(OP_ADD, a, b, vl, out)) add_r1(out, ui, uj, OP_ADD);
            if (a > 1 && b > 1 && eval_op_safe(OP_MUL, a, b, vl, out)) add_r1(out, ui, uj, OP_MUL);
            if (a > b) add_r1(a - b, ui, uj, OP_SUB);
            else if (b > a) add_r1(b - a, uj, ui, OP_SUB);
            if (b > 1 && (a % b) == 0) add_r1(a / b, ui, uj, OP_DIV);
            if (a > 1 && (b % a) == 0) add_r1(b / a, uj, ui, OP_DIV);
        }
    }
    std::sort(r1_raw.begin(), r1_raw.end());
    r1_raw.erase(std::unique(r1_raw.begin(), r1_raw.end(),
                             [](const auto& a, const auto& b) { return a.first == b.first; }),
                 r1_raw.end());
    if (r1_raw.size() > Engine2Context::MAX_R1) {
        // Uniform stride keep across sorted log range
        std::vector<std::pair<uint64_t, uint32_t>> kept;
        kept.reserve(Engine2Context::MAX_R1);
        for (size_t k = 0; k < Engine2Context::MAX_R1; ++k) {
            size_t idx = (k * r1_raw.size()) / Engine2Context::MAX_R1;
            kept.push_back(r1_raw[idx]);
        }
        r1_raw.swap(kept);
    }
    e2.r1_vals.reserve(r1_raw.size());
    e2.r1_recipes.reserve(r1_raw.size());
    for (size_t k = 0; k < r1_raw.size(); ++k) {
        e2.r1_vals.push_back(r1_raw[k].first);
        e2.r1_recipes.push_back(r1_raw[k].second);
        ws.bloom_e2_vr1.add(r1_raw[k].first);
        ws.map_e2_vr1.insert_if_absent(r1_raw[k].first, 0x80000000U | static_cast<uint32_t>(k));
    }

    const size_t nr1 = e2.r1_vals.size();
    if (nr1 == 0) return true;

    // 2. Build exact R2(V_45) = R1(V_45) op V_45 (<= 524,288 unique sorted + hashed)
    // Generate raw R2 in parallel into small per-thread vectors (~1M raw total -> ~12 MB!)
    const int T = std::max(1, std::min(num_threads, SharedMassiveWorkspace::MAX_THREADS));
    std::vector<std::vector<uint64_t>> r2_tv(T);
    std::vector<std::vector<uint32_t>> r2_tr(T);
#ifdef _OPENMP
#pragma omp parallel num_threads(T)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        size_t lo = (nr1 * static_cast<size_t>(tid)) / static_cast<size_t>(T);
        size_t hi = (nr1 * static_cast<size_t>(tid + 1)) / static_cast<size_t>(T);
        auto& lv = r2_tv[tid];
        auto& lr = r2_tr[tid];
        lv.reserve((hi - lo) * nv * 3 + 64);
        lr.reserve((hi - lo) * nv * 3 + 64);
        auto push_r2 = [&](uint64_t val, uint32_t r1i, uint8_t vi, uint8_t op, uint8_t ord) {
            uint32_t dummy = 0;
            if (ws.bloom_e2_vr1.may_have(val) && ws.map_e2_vr1.find(val, dummy)) return;
            lv.push_back(val);
            lr.push_back(Engine2Context::pack_r2(r1i, vi, op, ord));
        };
        for (size_t ri = lo; ri < hi; ++ri) {
            i64 a = static_cast<i64>(e2.r1_vals[ri]);
            uint32_t r1i = static_cast<uint32_t>(ri);
            for (size_t vi = 0; vi < nv; ++vi) {
                i64 b = e2.v_vals[vi];
                uint8_t v8 = static_cast<uint8_t>(vi);
                i128 s = static_cast<i128>(a) + static_cast<i128>(b);
                if (s <= vl128) push_r2(static_cast<uint64_t>(s), r1i, v8, OP_ADD, 0);
                if (a > b) push_r2(static_cast<uint64_t>(a - b), r1i, v8, OP_SUB, 0);
                else if (b > a) push_r2(static_cast<uint64_t>(b - a), r1i, v8, OP_SUB, 1);
                if (a > 1 && b > 1) {
                    i128 m = static_cast<i128>(a) * static_cast<i128>(b);
                    if (m <= vl128) push_r2(static_cast<uint64_t>(m), r1i, v8, OP_MUL, 0);
                    if ((a % b) == 0) push_r2(static_cast<uint64_t>(a / b), r1i, v8, OP_DIV, 0);
                    if ((b % a) == 0) push_r2(static_cast<uint64_t>(b / a), r1i, v8, OP_DIV, 1);
                }
            }
        }
    }

    size_t r2_tot = 0;
    for (int t = 0; t < T; ++t) r2_tot += r2_tv[t].size();
    e2.r2_vals.resize(r2_tot);
    e2.r2_recipes.resize(r2_tot);
    size_t off = 0;
    for (int t = 0; t < T; ++t) {
        if (!r2_tv[t].empty()) {
            std::memcpy(e2.r2_vals.data() + off, r2_tv[t].data(), r2_tv[t].size() * sizeof(uint64_t));
            std::memcpy(e2.r2_recipes.data() + off, r2_tr[t].data(), r2_tr[t].size() * sizeof(uint32_t));
            off += r2_tv[t].size();
        }
        r2_tv[t].clear(); r2_tv[t].shrink_to_fit();
        r2_tr[t].clear(); r2_tr[t].shrink_to_fit();
    }
    if (r2_tot > 1) {
        auto& sc0 = ws.tscratch[0];
        sort_bucket_bounded_ram(e2.r2_vals.data(), e2.r2_recipes.data(), r2_tot, sc0.tmp_v, sc0.tmp_r, sc0.hist);
        size_t dst = 0;
        for (size_t i = 0; i < r2_tot; ) {
            size_t j = i + 1;
            while (j < r2_tot && e2.r2_vals[j] == e2.r2_vals[i]) ++j;
            e2.r2_vals[dst] = e2.r2_vals[i];
            e2.r2_recipes[dst] = e2.r2_recipes[i];
            ++dst;
            i = j;
        }
        e2.r2_vals.resize(dst);
        e2.r2_recipes.resize(dst);
    }
    if (e2.r2_vals.size() > Engine2Context::MAX_R2) {
        std::vector<uint64_t> kv(Engine2Context::MAX_R2);
        std::vector<uint32_t> kr(Engine2Context::MAX_R2);
        const size_t old_n = e2.r2_vals.size();
        for (size_t k = 0; k < Engine2Context::MAX_R2; ++k) {
            size_t idx = (k * old_n) / Engine2Context::MAX_R2;
            kv[k] = e2.r2_vals[idx];
            kr[k] = e2.r2_recipes[idx];
        }
        e2.r2_vals.swap(kv);
        e2.r2_recipes.swap(kr);
    }

    ws.bloom_e2_r2.clear();
    ws.map_e2_r2.clear();
    const size_t nr2 = e2.r2_vals.size();
    for (size_t k = 0; k < nr2; ++k) {
        ws.bloom_e2_r2.add(e2.r2_vals[k]);
        ws.map_e2_r2.insert_if_absent(e2.r2_vals[k], static_cast<uint32_t>(k));
    }
    if (nr2 == 0) return true;

    // 3. Parallel Bucketed Generation of Massive R3 = R2 op V_45 (up to r3_cap = 24,000,000)
    //    Reuses the EXACT SAME ws.vals / ws.recipes buffer!
    std::vector<std::array<size_t, NUM_BUCKETS>> t_cnt(T);
    for (int t = 0; t < T; ++t) t_cnt[t].fill(0);

    const i64* v_ptr = e2.v_vals.data();
    const uint64_t* r2_ptr = e2.r2_vals.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(T)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        size_t lo = (nr2 * static_cast<size_t>(tid)) / static_cast<size_t>(T);
        size_t hi = (nr2 * static_cast<size_t>(tid + 1)) / static_cast<size_t>(T);
        auto& cnt = t_cnt[tid];
        for (size_t ri = lo; ri < hi; ++ri) {
            i64 a = static_cast<i64>(r2_ptr[ri]);
            for (size_t vi = 0; vi < nv; ++vi) {
                i64 b = v_ptr[vi];
                i128 s = static_cast<i128>(a) + static_cast<i128>(b);
                if (s <= vl128) ++cnt[val_bucket_512(static_cast<uint64_t>(s))];
                if (a > b) ++cnt[val_bucket_512(static_cast<uint64_t>(a - b))];
                else if (b > a) ++cnt[val_bucket_512(static_cast<uint64_t>(b - a))];
                if (a > 1 && b > 1) {
                    i128 m = static_cast<i128>(a) * static_cast<i128>(b);
                    if (m <= vl128) ++cnt[val_bucket_512(static_cast<uint64_t>(m))];
                    if ((a % b) == 0) ++cnt[val_bucket_512(static_cast<uint64_t>(a / b))];
                    if ((b % a) == 0) ++cnt[val_bucket_512(static_cast<uint64_t>(b / a))];
                }
            }
        }
    }

    std::array<size_t, NUM_BUCKETS> total_cnt{};
    for (int t = 0; t < T; ++t) {
        for (size_t b = 0; b < NUM_BUCKETS; ++b) total_cnt[b] += t_cnt[t][b];
    }

    std::array<size_t, NUM_BUCKETS> quota{};
    std::array<uint32_t, NUM_BUCKETS> thresh{};
    compute_stratified_quotas(total_cnt, static_cast<size_t>(r3_cap), max_target, quota, thresh);

    std::array<size_t, NUM_BUCKETS + 1> b_off{};
    std::vector<std::array<size_t, NUM_BUCKETS>> t_off(T), t_lim(T), t_written(T);
    size_t cur_off = 0;
    for (size_t b = 0; b < NUM_BUCKETS; ++b) {
        b_off[b] = cur_off;
        size_t q = quota[b], tc = total_cnt[b], rem_q = q;
        for (int t = 0; t < T; ++t) {
            t_off[t][b] = cur_off;
            size_t tq = 0;
            if (tc == 0 || q == 0) tq = 0;
            else if (q == tc) tq = t_cnt[t][b];
            else if (t == T - 1) tq = std::min(rem_q, t_cnt[t][b]);
            else {
                tq = static_cast<size_t>(
                    (static_cast<u128>(q) * static_cast<u128>(t_cnt[t][b])) / static_cast<u128>(tc));
                tq = std::min(tq, rem_q);
            }
            t_lim[t][b] = cur_off + tq;
            t_written[t][b] = 0;
            cur_off += tq;
            rem_q = (tq <= rem_q) ? (rem_q - tq) : 0;
        }
    }
    b_off[NUM_BUCKETS] = cur_off;
    if (cur_off == 0) return true;

    ws.vals.resize(cur_off);
    ws.recipes.resize(cur_off);
    uint64_t* out_v = ws.vals.data();
    uint32_t* out_r = ws.recipes.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(T)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        size_t lo = (nr2 * static_cast<size_t>(tid)) / static_cast<size_t>(T);
        size_t hi = (nr2 * static_cast<size_t>(tid + 1)) / static_cast<size_t>(T);

        static constexpr size_t BUF_K = 16;
        std::vector<uint64_t> bv(NUM_BUCKETS * BUF_K);
        std::vector<uint32_t> br(NUM_BUCKETS * BUF_K);
        std::array<uint8_t, NUM_BUCKETS> blen{};
        auto pos = t_off[tid];
        const auto& lim = t_lim[tid];

        auto flush_b = [&](uint32_t b) {
            uint8_t n = blen[b];
            if (!n) return;
            size_t p = pos[b];
            std::memcpy(out_v + p, bv.data() + static_cast<size_t>(b) * BUF_K, n * sizeof(uint64_t));
            std::memcpy(out_r + p, br.data() + static_cast<size_t>(b) * BUF_K, n * sizeof(uint32_t));
            pos[b] = p + n;
            blen[b] = 0;
        };

        auto emit_entry = [&](uint64_t v, uint32_t rec) {
            uint32_t b = val_bucket_512(v);
            if (pos[b] + blen[b] >= lim[b]) return;
            uint32_t th = thresh[b];
            if (th < 65536U && static_cast<uint32_t>(splitmix64(v) & 0xFFFFULL) >= th) return;
            uint8_t idx = blen[b]++;
            bv[static_cast<size_t>(b) * BUF_K + idx] = v;
            br[static_cast<size_t>(b) * BUF_K + idx] = rec;
            if (blen[b] == BUF_K) flush_b(b);
        };

        for (size_t ri = lo; ri < hi; ++ri) {
            i64 a = static_cast<i64>(r2_ptr[ri]);
            uint32_t r2i = static_cast<uint32_t>(ri);
            for (size_t vi = 0; vi < nv; ++vi) {
                i64 b = v_ptr[vi];
                uint8_t v8 = static_cast<uint8_t>(vi);
                i128 s = static_cast<i128>(a) + static_cast<i128>(b);
                if (s <= vl128) emit_entry(static_cast<uint64_t>(s), Engine2Context::pack_r3(r2i, v8, OP_ADD, 0));
                if (a > b) emit_entry(static_cast<uint64_t>(a - b), Engine2Context::pack_r3(r2i, v8, OP_SUB, 0));
                else if (b > a) emit_entry(static_cast<uint64_t>(b - a), Engine2Context::pack_r3(r2i, v8, OP_SUB, 1));
                if (a > 1 && b > 1) {
                    i128 m = static_cast<i128>(a) * static_cast<i128>(b);
                    if (m <= vl128) emit_entry(static_cast<uint64_t>(m), Engine2Context::pack_r3(r2i, v8, OP_MUL, 0));
                    if ((a % b) == 0) emit_entry(static_cast<uint64_t>(a / b), Engine2Context::pack_r3(r2i, v8, OP_DIV, 0));
                    if ((b % a) == 0) emit_entry(static_cast<uint64_t>(b / a), Engine2Context::pack_r3(r2i, v8, OP_DIV, 1));
                }
            }
        }
        for (uint32_t b = 0; b < NUM_BUCKETS; ++b) {
            flush_b(b);
            t_written[tid][b] = pos[b] - t_off[tid][b];
        }
    }

    const int sort_T = std::min(T, 8);
    std::array<size_t, NUM_BUCKETS> uniq_len{};
    uniq_len.fill(0);

#ifdef _OPENMP
#pragma omp parallel num_threads(sort_T)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        auto& sc = ws.tscratch[tid];
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int bi = 0; bi < static_cast<int>(NUM_BUCKETS); ++bi) {
            size_t b = static_cast<size_t>(bi);
            size_t base = b_off[b];
            size_t n = 0;
            for (int t = 0; t < T; ++t) {
                size_t w = t_written[t][b];
                if (w == 0) continue;
                size_t src = t_off[t][b];
                if (src != base + n) {
                    std::memmove(out_v + base + n, out_v + src, w * sizeof(uint64_t));
                    std::memmove(out_r + base + n, out_r + src, w * sizeof(uint32_t));
                }
                n += w;
            }
            if (n == 0) { uniq_len[b] = 0; continue; }
            sort_bucket_bounded_ram(out_v + base, out_r + base, n, sc.tmp_v, sc.tmp_r, sc.hist);

            size_t dst = 0;
            uint64_t* bv = out_v + base;
            uint32_t* br = out_r + base;
            for (size_t i = 0; i < n; ) {
                size_t j = i + 1;
                uint32_t best_r = br[i];
                while (j < n && bv[j] == bv[i]) {
                    if (br[j] < best_r) best_r = br[j];
                    ++j;
                }
                bv[dst] = bv[i];
                br[dst] = best_r;
                ++dst;
                i = j;
            }
            uniq_len[b] = dst;
        }
    }

    size_t total_uniq = 0;
    for (size_t b = 0; b < NUM_BUCKETS; ++b) {
        size_t u = uniq_len[b];
        if (u == 0) continue;
        size_t src = b_off[b];
        if (src != total_uniq) {
            std::memmove(out_v + total_uniq, out_v + src, u * sizeof(uint64_t));
            std::memmove(out_r + total_uniq, out_r + src, u * sizeof(uint32_t));
        }
        total_uniq += u;
    }
    ws.table_size = total_uniq;
    return true;
}

// Parallel Multi-Target Two-Pointer MITM on Shared S_r3 & S_r2 (Engine 2 — ZERO SPILLS!)
static void run_engine2_mitm(const Puzzle& p, const std::vector<i64>& targets,
                             const std::vector<int>& budgets,
                             const SharedMassiveWorkspace& ws, const Engine2Context& e2,
                             int num_threads, int max_div_transforms,
                             std::chrono::steady_clock::time_point deadline,
                             std::vector<Engine2Cand>& best_out) {
    const size_t NT = targets.size();
    const i64 vl = p.value_limit;
    const i128 vl128 = static_cast<i128>(vl);
    const size_t N3 = ws.table_size;
    const uint64_t* S3 = ws.vals.data();
    const uint32_t* R3 = ws.recipes.data();
    const size_t N2 = e2.r2_vals.size();
    const uint64_t* S2 = e2.r2_vals.data();
    const uint8_t s0 = e2.scratch[0];
    const uint8_t s1 = e2.scratch[1];

    best_out.assign(NT, Engine2Cand{});
    if (NT == 0) return;

    struct XForm {
        i64 X;
        i64 d;
        uint8_t d_vidx;
        int div_op;
    };
    std::vector<std::vector<XForm>> xforms(NT);
    for (size_t ti = 0; ti < NT; ++ti) {
        i64 T = targets[ti];
        xforms[ti].push_back(XForm{T, 1, 0, 0});
        if (budgets[ti] >= 6) {
            for (size_t vi = 0; vi < e2.v_vals.size(); ++vi) {
                i64 d = e2.v_vals[vi];
                if (d < 2) continue;
                if (d > 16) break;
                i128 xd = static_cast<i128>(T) * static_cast<i128>(d);
                if (xd > vl128) break;
                xforms[ti].push_back(XForm{static_cast<i64>(xd), d, static_cast<uint8_t>(vi), 1});
                if (static_cast<int>(xforms[ti].size()) >= 1 + max_div_transforms) break;
            }
        }
    }

    auto try_update = [&](Engine2Cand& dst, i64 T, int budget,
                          std::vector<Instr>&& ins, std::vector<RepairStep>&& st) {
        int c = static_cast<int>(ins.size());
        if (c > budget || c >= dst.cost) return;
        if (!e2.verify_zero_spill_cand(p, T, ins)) return;
        dst.cost = c;
        dst.instrs = std::move(ins);
        dst.steps = std::move(st);
        dst.out_reg = s0;
    };

    // Helper: append ± rem (rem in V_45 or R1(V_45)) onto s0 (s1 is FREE!), then optional / d
    auto append_rem_and_div = [&](std::vector<Instr>& ins, std::vector<RepairStep>& st,
                                  i64 mid_v, i64 X, i64 T, const XForm& xf,
                                  bool has_rem, i64 rem_v, uint32_t rem_tag, bool rem_add) {
        if (has_rem) {
            if (rem_tag & 0x80000000U) {
                e2.emit_r1(rem_tag & 0x7FFFFFFFU, s1, ins, st);
                ins.push_back(Instr{static_cast<uint8_t>(rem_add ? OP_ADD : OP_SUB), s0, s1, s0});
                st.push_back(RepairStep{X, mid_v, rem_v, static_cast<uint8_t>(rem_add ? OP_ADD : OP_SUB)});
            } else {
                uint8_t vr = e2.v_regs[rem_tag];
                ins.push_back(Instr{static_cast<uint8_t>(rem_add ? OP_ADD : OP_SUB), s0, vr, s0});
                st.push_back(RepairStep{X, mid_v, rem_v, static_cast<uint8_t>(rem_add ? OP_ADD : OP_SUB)});
            }
        }
        if (xf.div_op) {
            ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0});
            st.push_back(RepairStep{T, X, xf.d, OP_DIV});
        }
    };

    const int T_threads = std::max(1, std::min(num_threads, SharedMassiveWorkspace::MAX_THREADS));

    // Wave 1 (Fast, deterministic): Direct 0..4-op + 5-op R2 op R2 + 6..8-op (R2 op R3) +- {0, V_45, R1}
    struct FastJob { size_t ti; size_t xi; };
    std::vector<FastJob> fjobs;
    for (size_t ti = 0; ti < NT; ++ti) {
        if (budgets[ti] < 0) continue;
        for (size_t xi = 0; xi < xforms[ti].size(); ++xi) {
            fjobs.push_back(FastJob{ti, xi});
        }
    }
    std::vector<Engine2Cand> fres(fjobs.size());

#ifdef _OPENMP
#pragma omp parallel for num_threads(T_threads) schedule(dynamic, 1)
#endif
    for (int64_t ji = 0; ji < static_cast<int64_t>(fjobs.size()); ++ji) {
        if (std::chrono::steady_clock::now() >= deadline) continue;
        const auto& job = fjobs[static_cast<size_t>(ji)];
        const i64 T = targets[job.ti];
        const int budget = budgets[job.ti];
        const XForm xf = xforms[job.ti][job.xi];
        const i64 X = xf.X;
        auto& loc = fres[static_cast<size_t>(ji)];
        std::vector<Instr> ins;
        std::vector<RepairStep> st;
        ins.reserve(12);
        st.reserve(12);

        // 0..1-op: X in V_45 or R1
        uint32_t tag = 0;
        int rc = e2.probe_vr1(ws, static_cast<uint64_t>(X), tag);
        if (rc >= 0 && rc + xf.div_op < std::min(budget + 1, loc.cost)) {
            ins.clear(); st.clear();
            if (rc == 0) {
                if (xf.div_op) {
                    ins.push_back(Instr{OP_DIV, e2.v_regs[tag], e2.v_regs[xf.d_vidx], s0});
                    st.push_back(RepairStep{T, X, xf.d, OP_DIV});
                }
            } else {
                e2.emit_r1(tag & 0x7FFFFFFFU, s0, ins, st);
                if (xf.div_op) {
                    ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0});
                    st.push_back(RepairStep{T, X, xf.d, OP_DIV});
                }
            }
            try_update(loc, T, budget, std::move(ins), std::move(st));
        }
        // 2-op: X in R2
        uint32_t r2i = 0;
        if (2 + xf.div_op < std::min(budget + 1, loc.cost) &&
            e2.probe_r2(ws, static_cast<uint64_t>(X), r2i)) {
            ins.clear(); st.clear();
            e2.emit_r2(r2i, s0, ins, st);
            append_rem_and_div(ins, st, X, X, T, xf, false, 0, 0, false);
            try_update(loc, T, budget, std::move(ins), std::move(st));
        }
        // 3-op: X in S_r3
        uint32_t r3rec = 0;
        if (3 + xf.div_op < std::min(budget + 1, loc.cost) &&
            ws.binary_search_table(static_cast<uint64_t>(X), r3rec)) {
            ins.clear(); st.clear();
            e2.emit_r3(static_cast<uint64_t>(X), r3rec, s0, ins, st);
            append_rem_and_div(ins, st, X, X, T, xf, false, 0, 0, false);
            try_update(loc, T, budget, std::move(ins), std::move(st));
        }
        // 4-op: R3 op V_45
        if (4 + xf.div_op < std::min(budget + 1, loc.cost) && N3 > 0) {
            for (size_t vi = 0; vi < e2.v_vals.size(); ++vi) {
                i64 v = e2.v_vals[vi];
                uint8_t vr = e2.v_regs[vi];
                if (X > v && ws.binary_search_table(static_cast<uint64_t>(X - v), r3rec)) {
                    ins.clear(); st.clear();
                    e2.emit_r3(static_cast<uint64_t>(X - v), r3rec, s0, ins, st);
                    ins.push_back(Instr{OP_ADD, s0, vr, s0});
                    st.push_back(RepairStep{X, X - v, v, OP_ADD});
                    if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                    try_update(loc, T, budget, std::move(ins), std::move(st));
                }
                if (static_cast<i128>(X) + v <= vl128 &&
                    ws.binary_search_table(static_cast<uint64_t>(X + v), r3rec)) {
                    ins.clear(); st.clear();
                    e2.emit_r3(static_cast<uint64_t>(X + v), r3rec, s0, ins, st);
                    ins.push_back(Instr{OP_SUB, s0, vr, s0});
                    st.push_back(RepairStep{X, X + v, v, OP_SUB});
                    if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                    try_update(loc, T, budget, std::move(ins), std::move(st));
                }
                if (v > X && ws.binary_search_table(static_cast<uint64_t>(v - X), r3rec)) {
                    ins.clear(); st.clear();
                    e2.emit_r3(static_cast<uint64_t>(v - X), r3rec, s0, ins, st);
                    ins.push_back(Instr{OP_SUB, vr, s0, s0});
                    st.push_back(RepairStep{X, v, v - X, OP_SUB});
                    if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                    try_update(loc, T, budget, std::move(ins), std::move(st));
                }
                if (v > 1 && (X % v) == 0 && ws.binary_search_table(static_cast<uint64_t>(X / v), r3rec)) {
                    ins.clear(); st.clear();
                    e2.emit_r3(static_cast<uint64_t>(X / v), r3rec, s0, ins, st);
                    ins.push_back(Instr{OP_MUL, s0, vr, s0});
                    st.push_back(RepairStep{X, X / v, v, OP_MUL});
                    if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                    try_update(loc, T, budget, std::move(ins), std::move(st));
                }
            }
        }

        // 5-op R2 op R2 (and 6-op (R2 op R2) +- V_45, 7-op (R2 op R2) +- R1)
        if (N2 > 0 && 5 + xf.div_op < std::min(budget + 1, loc.cost)) {
            auto check_r2r2 = [&](size_t ia, size_t ib, uint8_t mid_op, i128 mv128) {
                if (mv128 < 1 || mv128 > vl128) return;
                i64 mv = static_cast<i64>(mv128);
                int cur_lim = std::min(budget, loc.cost - 1);
                if (mv == X) {
                    if (5 + xf.div_op > cur_lim) return;
                    ins.clear(); st.clear();
                    e2.emit_r2(static_cast<uint32_t>(ia), s0, ins, st);
                    if (ib != ia) {
                        e2.emit_r2(static_cast<uint32_t>(ib), s1, ins, st);
                        ins.push_back(Instr{mid_op, s0, s1, s0});
                    } else {
                        ins.push_back(Instr{mid_op, s0, s0, s0});
                    }
                    st.push_back(RepairStep{mv, static_cast<i64>(S2[ia]), static_cast<i64>(S2[ib]), mid_op});
                    append_rem_and_div(ins, st, mv, X, T, xf, false, 0, 0, false);
                    try_update(loc, T, budget, std::move(ins), std::move(st));
                    return;
                }
                if (6 + xf.div_op > cur_lim) return;
                i64 rem = (mv < X) ? (X - mv) : (mv - X);
                uint32_t rtag = 0;
                int cr = e2.probe_vr1(ws, static_cast<uint64_t>(rem), rtag);
                if (cr >= 0 && 6 + cr + xf.div_op <= cur_lim) {
                    ins.clear(); st.clear();
                    e2.emit_r2(static_cast<uint32_t>(ia), s0, ins, st);
                    if (ib != ia) {
                        e2.emit_r2(static_cast<uint32_t>(ib), s1, ins, st);
                        ins.push_back(Instr{mid_op, s0, s1, s0});
                    } else {
                        ins.push_back(Instr{mid_op, s0, s0, s0});
                    }
                    st.push_back(RepairStep{mv, static_cast<i64>(S2[ia]), static_cast<i64>(S2[ib]), mid_op});
                    append_rem_and_div(ins, st, mv, X, T, xf, true, rem, rtag, mv < X);
                    try_update(loc, T, budget, std::move(ins), std::move(st));
                } else if (8 + xf.div_op <= cur_lim) {
                    uint32_t r2_rem = 0;
                    if (e2.probe_r2(ws, static_cast<uint64_t>(rem), r2_rem)) {
                        ins.clear(); st.clear();
                        e2.emit_r2(static_cast<uint32_t>(ia), s0, ins, st);
                        if (ib != ia) {
                            e2.emit_r2(static_cast<uint32_t>(ib), s1, ins, st);
                            ins.push_back(Instr{mid_op, s0, s1, s0});
                        } else {
                            ins.push_back(Instr{mid_op, s0, s0, s0});
                        }
                        st.push_back(RepairStep{mv, static_cast<i64>(S2[ia]), static_cast<i64>(S2[ib]), mid_op});
                        e2.emit_r2(r2_rem, s1, ins, st);
                        uint8_t rop = (mv < X) ? OP_ADD : OP_SUB;
                        ins.push_back(Instr{rop, s0, s1, s0});
                        st.push_back(RepairStep{X, mv, rem, rop});
                        if (xf.div_op) {
                            ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0});
                            st.push_back(RepairStep{T, X, xf.d, OP_DIV});
                        }
                        try_update(loc, T, budget, std::move(ins), std::move(st));
                    }
                }
            };
            // R2 * R2
            uint64_t rt = static_cast<uint64_t>(exact_isqrt(X));
            size_t j = N2 - 1;
            for (size_t i = 0; i < N2 && S2[i] <= rt; ++i) {
                uint64_t si = S2[i];
                if (si < 2) continue;
                uint64_t q = static_cast<uint64_t>(X) / si;
                while (j > i && S2[j] > q) --j;
                check_r2r2(i, j, OP_MUL, static_cast<i128>(si) * S2[j]);
                if (j + 1 < N2) check_r2r2(i, j + 1, OP_MUL, static_cast<i128>(si) * S2[j + 1]);
            }
            // R2 + R2
            j = N2 - 1;
            for (size_t i = 0; i < N2 && S2[i] <= static_cast<uint64_t>(X / 2); ++i) {
                uint64_t want = static_cast<uint64_t>(X) - S2[i];
                while (j > i && S2[j] > want) --j;
                check_r2r2(i, j, OP_ADD, static_cast<i128>(S2[i]) + S2[j]);
                if (j + 1 < N2) check_r2r2(i, j + 1, OP_ADD, static_cast<i128>(S2[i]) + S2[j + 1]);
            }
            // R2 - R2
            j = 0;
            for (size_t i = 0; i < N2; ++i) {
                i128 want128 = static_cast<i128>(S2[i]) + X;
                if (want128 > vl128) break;
                uint64_t want = static_cast<uint64_t>(want128);
                while (j < N2 && S2[j] < want) ++j;
                if (j < N2) check_r2r2(j, i, OP_SUB, static_cast<i128>(S2[j]) - S2[i]);
                if (j > i + 1) check_r2r2(j - 1, i, OP_SUB, static_cast<i128>(S2[j - 1]) - S2[i]);
            }
        }

        // 6-op R2 op R3 + 7-op (R2 op R3) +- V_45 + 8-op (R2 op R3) +- R1 (2 scratch s0, s1!)
        if (N3 > 0 && N2 > 0 && 6 + xf.div_op < std::min(budget + 1, loc.cost)) {
            auto check_r3r2 = [&](size_t j3, size_t i2, uint8_t mid_op, bool rev_sub, i128 mv128) {
                if (mv128 < 1 || mv128 > vl128) return;
                i64 mv = static_cast<i64>(mv128);
                int cur_lim = std::min(budget, loc.cost - 1);
                i64 a = rev_sub ? static_cast<i64>(S2[i2]) : static_cast<i64>(S3[j3]);
                i64 b = rev_sub ? static_cast<i64>(S3[j3]) : static_cast<i64>(S2[i2]);
                auto emit_mid = [&]() {
                    ins.clear(); st.clear();
                    e2.emit_r3(S3[j3], R3[j3], s0, ins, st);
                    e2.emit_r2(static_cast<uint32_t>(i2), s1, ins, st);
                    ins.push_back(Instr{mid_op, rev_sub ? s1 : s0, rev_sub ? s0 : s1, s0});
                    st.push_back(RepairStep{mv, a, b, mid_op});
                };
                if (mv == X) {
                    if (6 + xf.div_op > cur_lim) return;
                    emit_mid();
                    append_rem_and_div(ins, st, mv, X, T, xf, false, 0, 0, false);
                    try_update(loc, T, budget, std::move(ins), std::move(st));
                    return;
                }
                if (7 + xf.div_op > cur_lim) return;
                i64 rem = (mv < X) ? (X - mv) : (mv - X);
                uint32_t rtag = 0;
                int cr = e2.probe_vr1(ws, static_cast<uint64_t>(rem), rtag);
                if (cr >= 0 && 7 + cr + xf.div_op <= cur_lim) {
                    emit_mid();
                    append_rem_and_div(ins, st, mv, X, T, xf, true, rem, rtag, mv < X);
                    try_update(loc, T, budget, std::move(ins), std::move(st));
                } else if (9 + xf.div_op <= cur_lim) {
                    uint32_t r2_rem = 0;
                    if (e2.probe_r2(ws, static_cast<uint64_t>(rem), r2_rem)) {
                        emit_mid();
                        e2.emit_r2(r2_rem, s1, ins, st);
                        uint8_t rop = (mv < X) ? OP_ADD : OP_SUB;
                        ins.push_back(Instr{rop, s0, s1, s0});
                        st.push_back(RepairStep{X, mv, rem, rop});
                        if (xf.div_op) {
                            ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0});
                            st.push_back(RepairStep{T, X, xf.d, OP_DIV});
                        }
                        try_update(loc, T, budget, std::move(ins), std::move(st));
                    }
                }
            };

            // R3 * R2 (division-free linear walk + 1024-step gallop on S3!)
            const u128 X128 = static_cast<u128>(X);
            size_t j = N3 - 1;
            for (size_t i = 0; i < N2; ++i) {
                if ((i & 32767ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                uint64_t s2v = S2[i];
                if (s2v < 2) continue;
                u128 s2_128 = static_cast<u128>(s2v);
                if (s2_128 > X128) break;
                if (j >= 1024 && s2_128 * S3[j - 1024] > X128) {
                    uint64_t q = static_cast<uint64_t>(X) / s2v;
                    j = static_cast<size_t>(std::upper_bound(S3, S3 + j + 1, q) - S3);
                    if (j > 0) --j;
                } else {
                    while (j > 0 && s2_128 * S3[j] > X128) --j;
                }
                check_r3r2(j, i, OP_MUL, false, static_cast<i128>(S3[j]) * s2v);
                if (j + 1 < N3) check_r3r2(j + 1, i, OP_MUL, false, static_cast<i128>(S3[j + 1]) * s2v);
            }
            // R3 + R2
            j = N3 - 1;
            for (size_t i = 0; i < N2; ++i) {
                if ((i & 32767ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                uint64_t s2v = S2[i];
                if (s2v >= static_cast<uint64_t>(X)) break;
                uint64_t want = static_cast<uint64_t>(X) - s2v;
                if (j >= 1024 && S3[j - 1024] > want) {
                    j = static_cast<size_t>(std::upper_bound(S3, S3 + j + 1, want) - S3);
                    if (j > 0) --j;
                } else {
                    while (j > 0 && S3[j] > want) --j;
                }
                check_r3r2(j, i, OP_ADD, false, static_cast<i128>(S3[j]) + s2v);
                if (j + 1 < N3) check_r3r2(j + 1, i, OP_ADD, false, static_cast<i128>(S3[j + 1]) + s2v);
            }
            // R3 - R2
            j = 0;
            for (size_t i = 0; i < N2; ++i) {
                if ((i & 32767ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                i128 want128 = static_cast<i128>(X) + S2[i];
                if (want128 > vl128) break;
                uint64_t want = static_cast<uint64_t>(want128);
                if (j + 1024 < N3 && S3[j + 1024] < want) {
                    j = static_cast<size_t>(std::lower_bound(S3 + j, S3 + N3, want) - S3);
                } else {
                    while (j < N3 && S3[j] < want) ++j;
                }
                if (j < N3) check_r3r2(j, i, OP_SUB, false, static_cast<i128>(S3[j]) - S2[i]);
                if (j > 0 && S3[j - 1] > S2[i]) check_r3r2(j - 1, i, OP_SUB, false, static_cast<i128>(S3[j - 1]) - S2[i]);
            }
            // R2 - R3
            j = 0;
            for (size_t i = 0; i < N2; ++i) {
                if (S2[i] <= static_cast<uint64_t>(X)) continue;
                uint64_t want = S2[i] - static_cast<uint64_t>(X);
                if (j + 1024 < N3 && S3[j + 1024] < want) {
                    j = static_cast<size_t>(std::lower_bound(S3 + j, S3 + N3, want) - S3);
                } else {
                    while (j < N3 && S3[j] < want) ++j;
                }
                if (j < N3 && S2[i] > S3[j]) check_r3r2(j, i, OP_SUB, true, static_cast<i128>(S2[i]) - S3[j]);
                if (j > 0 && S2[i] > S3[j - 1]) check_r3r2(j - 1, i, OP_SUB, true, static_cast<i128>(S2[i]) - S3[j - 1]);
            }
        }
    }

    // Deterministic merge of Wave 1
    for (size_t ji = 0; ji < fjobs.size(); ++ji) {
        size_t ti = fjobs[ji].ti;
        if (fres[ji].cost < best_out[ti].cost) best_out[ti] = std::move(fres[ji]);
    }

    if (N3 == 0 || std::chrono::steady_clock::now() >= deadline) return;

    // Wave 2 (Massive Parallel Shared-Table Two-Pointer R3 op R3):
    //   7-op R3 op R3, 8-op (R3 op R3) +- V_45, 9-op (R3 op R3) +- R1(V_45) — ALL ZERO SPILLS!
    struct MassiveJob {
        size_t ti;
        size_t xi;
        uint8_t op_kind;  // 0: MUL, 1: ADD, 2: SUB
        int eff_budget;
    };
    std::vector<MassiveJob> mjobs;
    for (size_t xi_pass = 0; xi_pass < 5; ++xi_pass) {
        for (size_t ti = 0; ti < NT; ++ti) {
            if (xi_pass >= xforms[ti].size()) continue;
            const auto& xf = xforms[ti][xi_pass];
            int eb = std::min(budgets[ti], best_out[ti].cost - 1);
            if (7 + xf.div_op > eb) continue;
            // Skip T*d R3xR3 if we already beat 7 ops
            if (xf.div_op > 0 && best_out[ti].cost <= 7) continue;
            for (uint8_t opk = 0; opk < 3; ++opk) {
                mjobs.push_back(MassiveJob{ti, xi_pass, opk, eb});
            }
        }
    }
    if (mjobs.empty()) return;

    std::vector<Engine2Cand> mres(mjobs.size());

#ifdef _OPENMP
#pragma omp parallel for num_threads(T_threads) schedule(dynamic, 1)
#endif
    for (int64_t ji = 0; ji < static_cast<int64_t>(mjobs.size()); ++ji) {
        if (std::chrono::steady_clock::now() >= deadline) continue;
        const auto& job = mjobs[static_cast<size_t>(ji)];
        const i64 T = targets[job.ti];
        const XForm xf = xforms[job.ti][job.xi];
        const i64 X = xf.X;
        const int eb = job.eff_budget;
        auto& loc = mres[static_cast<size_t>(ji)];
        std::vector<Instr> ins;
        std::vector<RepairStep> st;
        ins.reserve(12);
        st.reserve(12);

        auto check_crossing = [&](size_t ia, size_t ib, uint8_t mid_op, i128 mv128) {
            if (mv128 < 1 || mv128 > vl128) return;
            int cur_lim = std::min(eb, loc.cost - 1);
            if (7 + xf.div_op > cur_lim) return;
            i64 mv = static_cast<i64>(mv128);
            if (mv == X) {
                ins.clear(); st.clear();
                e2.emit_r3(S3[ia], R3[ia], s0, ins, st);
                if (ib != ia) {
                    e2.emit_r3(S3[ib], R3[ib], s1, ins, st);
                    ins.push_back(Instr{mid_op, s0, s1, s0});
                } else {
                    ins.push_back(Instr{mid_op, s0, s0, s0});
                }
                st.push_back(RepairStep{mv, static_cast<i64>(S3[ia]), static_cast<i64>(S3[ib]), mid_op});
                append_rem_and_div(ins, st, mv, X, T, xf, false, 0, 0, false);
                try_update(loc, T, eb, std::move(ins), std::move(st));
                return;
            }
            if (8 + xf.div_op > cur_lim) return;
            i64 rem = (mv < X) ? (X - mv) : (mv - X);
            if (!ws.bloom_e2_vr1.may_have(static_cast<uint64_t>(rem))) return;
            uint32_t rtag = 0;
            if (!ws.map_e2_vr1.find(static_cast<uint64_t>(rem), rtag)) return;
            int cr = (rtag & 0x80000000U) ? 1 : 0;
            if (8 + cr + xf.div_op > cur_lim) return;
            ins.clear(); st.clear();
            e2.emit_r3(S3[ia], R3[ia], s0, ins, st);
            if (ib != ia) {
                e2.emit_r3(S3[ib], R3[ib], s1, ins, st);
                ins.push_back(Instr{mid_op, s0, s1, s0});
            } else {
                ins.push_back(Instr{mid_op, s0, s0, s0});
            }
            st.push_back(RepairStep{mv, static_cast<i64>(S3[ia]), static_cast<i64>(S3[ib]), mid_op});
            append_rem_and_div(ins, st, mv, X, T, xf, true, rem, rtag, mv < X);
            try_update(loc, T, eb, std::move(ins), std::move(st));
        };

        if (job.op_kind == 0) {
            // Multiplicative: X ≈ S3[i] * S3[j], i <= j (division-free inner loop!)
            const uint64_t rt = static_cast<uint64_t>(exact_isqrt(X));
            const u128 X128 = static_cast<u128>(X);
            const uint64_t smax = S3[N3 - 1];
            uint64_t min_si = (smax > 0) ? (static_cast<uint64_t>(X) / smax) : 0ULL;
            if (min_si > 1) --min_si;
            size_t i_start = static_cast<size_t>(std::lower_bound(S3, S3 + N3, min_si) - S3);
            size_t j = N3 - 1;
            for (size_t i = i_start; i < N3 && S3[i] <= rt; ++i) {
                if ((i & 65535ULL) == 0) {
                    if (std::chrono::steady_clock::now() >= deadline || 7 + xf.div_op >= loc.cost) break;
                }
                const uint64_t si = S3[i];
                if (si < 2) continue;
                const u128 si128 = static_cast<u128>(si);
                if (j > i + 512 && si128 * S3[j - 512] > X128) {
                    uint64_t q = static_cast<uint64_t>(X) / si;
                    j = static_cast<size_t>(std::upper_bound(S3 + i, S3 + j + 1, q) - S3);
                    if (j > i) --j;
                } else {
                    while (j > i && si128 * S3[j] > X128) --j;
                }
                check_crossing(i, j, OP_MUL, static_cast<i128>(si) * S3[j]);
                if (j + 1 < N3) check_crossing(i, j + 1, OP_MUL, static_cast<i128>(si) * S3[j + 1]);
            }
        } else if (job.op_kind == 1) {
            // Additive: X ≈ S3[i] + S3[j], i <= j
            const uint64_t half_x = static_cast<uint64_t>(X / 2);
            const uint64_t smax = S3[N3 - 1];
            if (static_cast<i128>(smax) + smax < X) {
                check_crossing(N3 - 1, N3 - 1, OP_ADD, static_cast<i128>(smax) + smax);
            } else {
                uint64_t min_si = (static_cast<uint64_t>(X) > smax) ? (static_cast<uint64_t>(X) - smax) : 0ULL;
                size_t i_start = static_cast<size_t>(std::lower_bound(S3, S3 + N3, min_si) - S3);
                if (i_start > 0) --i_start;
                size_t j = static_cast<size_t>(std::upper_bound(S3, S3 + N3, static_cast<uint64_t>(X)) - S3);
                if (j >= N3) j = N3 - 1;
                for (size_t i = i_start; i < N3 && S3[i] <= half_x; ++i) {
                    if ((i & 65535ULL) == 0) {
                        if (std::chrono::steady_clock::now() >= deadline || 7 + xf.div_op >= loc.cost) break;
                    }
                    const uint64_t si = S3[i];
                    const uint64_t want = static_cast<uint64_t>(X) - si;
                    if (j > i + 512 && S3[j - 512] > want) {
                        j = static_cast<size_t>(std::upper_bound(S3 + i, S3 + j + 1, want) - S3);
                        if (j > i) --j;
                    } else {
                        while (j > i && S3[j] > want) --j;
                    }
                    check_crossing(i, j, OP_ADD, static_cast<i128>(si) + S3[j]);
                    if (j + 1 < N3) check_crossing(i, j + 1, OP_ADD, static_cast<i128>(si) + S3[j + 1]);
                }
            }
        } else {
            // Subtractive: X ≈ S3[j] - S3[i], i < j
            if (S3[N3 - 1] <= static_cast<uint64_t>(X)) {
                if (S3[N3 - 1] > S3[0]) {
                    check_crossing(N3 - 1, 0, OP_SUB, static_cast<i128>(S3[N3 - 1]) - S3[0]);
                }
            } else {
                size_t j = static_cast<size_t>(std::lower_bound(S3, S3 + N3, S3[0] + static_cast<uint64_t>(X)) - S3);
                for (size_t i = 0; i < N3; ++i) {
                    if ((i & 65535ULL) == 0) {
                        if (std::chrono::steady_clock::now() >= deadline || 7 + xf.div_op >= loc.cost) break;
                    }
                    i128 want128 = static_cast<i128>(S3[i]) + X;
                    if (want128 > vl128) break;
                    uint64_t want = static_cast<uint64_t>(want128);
                    if (j + 512 < N3 && S3[j + 512] < want) {
                        j = static_cast<size_t>(std::lower_bound(S3 + j, S3 + N3, want) - S3);
                    } else {
                        while (j < N3 && S3[j] < want) ++j;
                    }
                    if (j < N3) check_crossing(j, i, OP_SUB, static_cast<i128>(S3[j]) - S3[i]);
                    if (j > i + 1) check_crossing(j - 1, i, OP_SUB, static_cast<i128>(S3[j - 1]) - S3[i]);
                    if (j >= N3) break;
                }
            }
        }
    }

    // Deterministic merge of Wave 2
    for (size_t ji = 0; ji < mjobs.size(); ++ji) {
        size_t ti = mjobs[ji].ti;
        if (mres[ji].cost < best_out[ti].cost) best_out[ti] = std::move(mres[ji]);
    }
}

// Try compiling a batch of Engine 2 value-level steps directly onto the end of P_base
// with zero spills by remapping source values to P_base's final register state!
static bool append_e2_steps_zero_spill(const Puzzle& p, const std::vector<Instr>& p_base,
                                       const std::vector<std::pair<i64, std::vector<RepairStep>>>& items,
                                       std::vector<Instr>& out_prog) {
    const int R = p.registers;
    std::array<i64, 64> regs{};
    std::array<bool, 64> def{};
    if (!simulate_program_final_regs(p, p_base, regs, def)) return false;

    std::unordered_map<i64, uint8_t> val_to_reg;
    for (int r = 0; r < R; ++r) {
        if (def[r] && val_to_reg.find(regs[r]) == val_to_reg.end()) {
            val_to_reg[regs[r]] = static_cast<uint8_t>(r);
        }
    }

    // Collect all base values read across remaining items to protect them from being overwritten
    out_prog = p_base;
    for (size_t idx = 0; idx < items.size(); ++idx) {
        i64 T = items[idx].first;
        const auto& steps = items[idx].second;
        if (val_to_reg.count(T)) continue;

        // Protect values needed by items[idx..end]
        std::array<bool, 64> protect{};
        std::unordered_set<i64> produced_later;
        for (size_t k = idx; k < items.size(); ++k) {
            std::unordered_set<i64> prod_k;
            for (const auto& st : items[k].second) {
                if (!prod_k.count(st.a)) {
                    auto it = val_to_reg.find(st.a);
                    if (it != val_to_reg.end()) protect[it->second] = true;
                }
                if (!prod_k.count(st.b)) {
                    auto it = val_to_reg.find(st.b);
                    if (it != val_to_reg.end()) protect[it->second] = true;
                }
                prod_k.insert(st.val);
            }
        }

        // Check all leaf inputs of `steps` are in val_to_reg, and allocate non-protected scratch regs!
        std::unordered_map<i64, uint8_t> local_reg;
        std::vector<uint8_t> free_scratch;
        for (int r = 0; r < R; ++r) {
            if (!protect[r]) free_scratch.push_back(static_cast<uint8_t>(r));
        }

        // Track last step index using each local intermediate value
        std::unordered_map<i64, int> last_use;
        for (size_t k = 0; k < steps.size(); ++k) {
            last_use[steps[k].a] = static_cast<int>(k);
            last_use[steps[k].b] = static_cast<int>(k);
        }
        std::array<i64, 64> scratch_owner{};
        scratch_owner.fill(-1);

        for (size_t k = 0; k < steps.size(); ++k) {
            const auto& st = steps[k];
            if (val_to_reg.count(st.val) || local_reg.count(st.val)) continue;
            uint8_t ri = 255, rj = 255;
            if (auto it = local_reg.find(st.a); it != local_reg.end()) ri = it->second;
            else if (auto it2 = val_to_reg.find(st.a); it2 != val_to_reg.end()) ri = it2->second;
            if (auto it = local_reg.find(st.b); it != local_reg.end()) rj = it->second;
            else if (auto it2 = val_to_reg.find(st.b); it2 != val_to_reg.end()) rj = it2->second;
            if (ri == 255 || rj == 255) return false;

            uint8_t dst = 255;
            // Reuse a dying local scratch register first!
            if (local_reg.count(st.a) && last_use[st.a] == static_cast<int>(k)) dst = ri;
            else if (local_reg.count(st.b) && last_use[st.b] == static_cast<int>(k)) dst = rj;
            else {
                for (uint8_t sr : free_scratch) {
                    if (scratch_owner[sr] == -1) {
                        dst = sr;
                        break;
                    }
                }
            }
            if (dst == 255) return false;

            out_prog.push_back(Instr{st.op, ri, rj, dst});
            // Free dying scratch operands
            if (local_reg.count(st.a) && last_use[st.a] == static_cast<int>(k)) {
                scratch_owner[ri] = -1;
                local_reg.erase(st.a);
            }
            if (st.b != st.a && local_reg.count(st.b) && last_use[st.b] == static_cast<int>(k)) {
                scratch_owner[rj] = -1;
                local_reg.erase(st.b);
            }
            if (st.val == T) {
                // Promote solved target T into dst (unused register)!
                regs[dst] = T;
                def[dst] = true;
                val_to_reg[T] = dst;
                scratch_owner[dst] = -1;
            } else if (last_use.count(st.val) && last_use[st.val] > static_cast<int>(k)) {
                local_reg[st.val] = dst;
                scratch_owner[dst] = st.val;
            } else {
                scratch_owner[dst] = -1;
            }
        }
    }
    return true;
}

// ============================================================================
// 9. Fast V_avail Backward Beam Fallback (for uncovered residual targets in
//    Locked-Target Unfreezing & Heavy-Cluster Batch Ruin!)
// ============================================================================

static bool fast_beam_repair_target(const Puzzle& p, const std::vector<DagNode>& d_base,
                                    i64 T, int budget, int beam_w,
                                    std::chrono::steady_clock::time_point deadline,
                                    std::vector<RepairStep>& out_steps) {
    out_steps.clear();
    const i64 vl = p.value_limit;
    const i128 vl128 = static_cast<i128>(vl);

    std::vector<i64> avail;
    std::unordered_set<i64> base_set;
    base_set.reserve(d_base.size() * 2 + 16);
    avail.reserve(d_base.size());
    for (const auto& dn : d_base) {
        i64 v = static_cast<i64>(dn.val);
        if (base_set.insert(v).second) avail.push_back(v);
    }
    if (base_set.count(T)) return true;
    if (budget <= 0) return false;

    std::sort(avail.begin(), avail.end());
    const size_t nv = avail.size();

    // Build compact R1 map on up to 96 smallest/diverse nodes (fast < 1 ms!)
    std::vector<i64> v_sub;
    v_sub.reserve(96);
    if (nv <= 96) {
        v_sub = avail;
    } else {
        for (size_t i = 0; i < 48; ++i) v_sub.push_back(avail[i]);
        for (size_t i = 0; i < 48; ++i) {
            size_t idx = 48 + (i * (nv - 48)) / 48;
            v_sub.push_back(avail[idx]);
        }
    }
    std::unordered_map<i64, std::tuple<i64, i64, uint8_t>> r1_map;
    r1_map.reserve(v_sub.size() * v_sub.size() + 32);
    auto add_r1 = [&](i64 val, i64 a, i64 b, uint8_t op) {
        if (!base_set.count(val) && r1_map.find(val) == r1_map.end()) {
            r1_map[val] = {a, b, op};
        }
    };
    for (size_t i = 0; i < v_sub.size(); ++i) {
        i64 a = v_sub[i], out = 0;
        if (eval_op_safe(OP_ADD, a, a, vl, out)) add_r1(out, a, a, OP_ADD);
        if (a > 1 && eval_op_safe(OP_MUL, a, a, vl, out)) add_r1(out, a, a, OP_MUL);
        if (a > 1) add_r1(1, a, a, OP_DIV);
        for (size_t j = i + 1; j < v_sub.size(); ++j) {
            i64 b = v_sub[j];
            if (eval_op_safe(OP_ADD, a, b, vl, out)) add_r1(out, a, b, OP_ADD);
            if (a > 1 && b > 1 && eval_op_safe(OP_MUL, a, b, vl, out)) add_r1(out, a, b, OP_MUL);
            if (a > b) add_r1(a - b, a, b, OP_SUB);
            else if (b > a) add_r1(b - a, b, a, OP_SUB);
            if (b > 1 && (a % b) == 0) add_r1(a / b, a, b, OP_DIV);
            if (a > 1 && (b % a) == 0) add_r1(b / a, b, a, OP_DIV);
        }
    }

    // 1-op check
    if (auto it = r1_map.find(T); it != r1_map.end()) {
        auto [a, b, op] = it->second;
        out_steps.push_back(RepairStep{T, a, b, op});
        return true;
    }
    if (budget == 1) return false;

    // Fast backward beam search
    struct BNode {
        i64 val;
        int g;
        int parent;
        i64 aux;     // v in V_avail used in transition
        uint8_t op;  // forward op producing parent.val from (val, aux) or (aux, val)
        uint8_t rev; // 0: parent = val op aux, 1: parent = aux op val
        double f;
    };
    std::vector<BNode> pool;
    pool.reserve(static_cast<size_t>(beam_w) * 14);
    pool.push_back(BNode{T, 0, -1, 0, 0, 0, static_cast<double>(bitlen64(T)) / 5.5});

    std::unordered_map<i64, int> best_g;
    best_g.reserve(static_cast<size_t>(beam_w) * 16);
    best_g[T] = 0;

    std::vector<int> frontier = {0};
    int best_cost = budget + 1;
    std::vector<RepairStep> best_chain;

    auto reconstruct = [&](int bidx, const std::vector<RepairStep>& prefix) {
        std::vector<RepairStep> raw = prefix;
        int cur = bidx;
        while (cur > 0) {
            const BNode& bn = pool[cur];
            i64 pval = pool[bn.parent].val;
            if (bn.rev == 0) raw.push_back(RepairStep{pval, bn.val, bn.aux, bn.op});
            else raw.push_back(RepairStep{pval, bn.aux, bn.val, bn.op});
            cur = bn.parent;
        }
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(base_set, T, vl, raw, clean);
        if (c < best_cost) {
            best_cost = c;
            best_chain = std::move(clean);
        }
    };

    for (int depth = 0; depth < budget && !frontier.empty(); ++depth) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        if (depth >= best_cost) break;

        std::vector<int> next_f;
        next_f.reserve(static_cast<size_t>(beam_w) * 4);

        auto push = [&](i64 nv_val, int ng, int par, i64 aux, uint8_t op, uint8_t rev) {
            if (nv_val < 1 || nv_val > vl || ng >= best_cost) return;
            if (base_set.count(nv_val)) {
                int nid = static_cast<int>(pool.size());
                pool.push_back(BNode{nv_val, ng, par, aux, op, rev, 0.0});
                reconstruct(nid, {});
                return;
            }
            if (ng + 1 < best_cost) {
                if (auto it = r1_map.find(nv_val); it != r1_map.end()) {
                    auto [a, b, r1op] = it->second;
                    int nid = static_cast<int>(pool.size());
                    pool.push_back(BNode{nv_val, ng, par, aux, op, rev, 0.0});
                    reconstruct(nid, {RepairStep{nv_val, a, b, r1op}});
                    return;
                }
            }
            if (ng + 1 >= best_cost) return;
            auto it = best_g.find(nv_val);
            if (it != best_g.end() && it->second <= ng) return;
            best_g[nv_val] = ng;
            double f = static_cast<double>(ng) + static_cast<double>(bitlen64(nv_val)) / 5.4;
            int nid = static_cast<int>(pool.size());
            pool.push_back(BNode{nv_val, ng, par, aux, op, rev, f});
            next_f.push_back(nid);
        };

        for (size_t fi = 0; fi < frontier.size(); ++fi) {
            int bidx = frontier[fi];
            const i64 x = pool[bidx].val;
            const int g = pool[bidx].g;
            if (g + 1 >= best_cost) continue;

            // Nearest neighbors in avail for +-
            auto it = std::lower_bound(avail.begin(), avail.end(), x);
            for (int k = 0; k < 6 && it != avail.end(); ++k, ++it) {
                i64 u = *it;
                if (u > x) push(u - x, g + 1, bidx, u, OP_SUB, 1);
            }
            it = std::lower_bound(avail.begin(), avail.end(), x);
            for (int k = 0; k < 6 && it != avail.begin(); ++k) {
                --it;
                i64 u = *it;
                if (x > u) push(x - u, g + 1, bidx, u, OP_ADD, 0);
            }
            // Small + medium multipliers & divisors
            for (size_t vi = 0; vi < nv; ++vi) {
                i64 u = avail[vi];
                if (u < 2) continue;
                if ((x % u) == 0) push(x / u, g + 1, bidx, u, OP_MUL, 0);
                if (u <= 16 && fi < 64 && static_cast<i128>(x) * u <= vl128) {
                    push(x * u, g + 1, bidx, u, OP_DIV, 0);
                }
                if (vi < 32 && x > u) push(x - u, g + 1, bidx, u, OP_ADD, 0);
                if (vi < 32 && static_cast<i128>(x) + u <= vl128) push(x + u, g + 1, bidx, u, OP_SUB, 0);
                // 2-op quotient jump: x = q*u +- rem
                if (u >= 3 && u < x && g + 2 < best_cost) {
                    i64 q0 = x / u;
                    i64 r0 = x - q0 * u;
                    if (r0 > 0 && base_set.count(r0)) {
                        int nid = static_cast<int>(pool.size());
                        pool.push_back(BNode{x - r0, g + 1, bidx, r0, OP_ADD, 0, 0.0});
                        push(q0, g + 2, nid, u, OP_MUL, 0);
                    }
                    i64 q1 = q0 + 1;
                    i64 r1 = u - r0;
                    if (r0 > 0 && static_cast<i128>(q1) * u <= vl128 && base_set.count(r1)) {
                        int nid = static_cast<int>(pool.size());
                        pool.push_back(BNode{q1 * u, g + 1, bidx, r1, OP_SUB, 0, 0.0});
                        push(q1, g + 2, nid, u, OP_MUL, 0);
                    }
                }
            }
        }
        if (next_f.empty()) break;
        if (static_cast<int>(next_f.size()) > beam_w) {
            std::nth_element(next_f.begin(), next_f.begin() + beam_w, next_f.end(),
                             [&](int a, int b) {
                                 if (pool[a].f != pool[b].f) return pool[a].f < pool[b].f;
                                 return pool[a].val < pool[b].val;
                             });
            next_f.resize(static_cast<size_t>(beam_w));
        }
        std::sort(next_f.begin(), next_f.end(), [&](int a, int b) {
            if (pool[a].f != pool[b].f) return pool[a].f < pool[b].f;
            return pool[a].val < pool[b].val;
        });
        frontier = std::move(next_f);
    }

    if (best_cost <= budget) {
        out_steps = std::move(best_chain);
        return true;
    }
    return false;
}

// ============================================================================
// 10. Iterative Multi-Round Batch Ruin & Massive-MITM Optimization Loop
// ============================================================================

static std::vector<Instr> optimize_massive_mitm(const Puzzle& p,
                                                const std::vector<Instr>& input_prog,
                                                const MassiveOpts& opts,
                                                SharedMassiveWorkspace& ws,
                                                int num_threads) {
    const auto start_tp = std::chrono::steady_clock::now();
    const auto hard_deadline =
        start_tp + std::chrono::milliseconds(static_cast<int64_t>(opts.time_per_puzzle * 1000.0));

    std::vector<Instr> P_best = input_prog;
    if (!verify_program_exact(p, P_best)) return input_prog;

    // Initial fast SSA CSE + DCE + DAG polish (ALWAYS safe and fast even on tiny puzzles!)
    auto try_commit_prog = [&](const std::vector<Instr>& cand) -> bool {
        if (cand.size() >= P_best.size()) return false;
        if (!verify_program_exact(p, cand)) return false;
        P_best = cand;
        auto pol = post_cse_dce_program(p, P_best);
        if (pol.size() < P_best.size() && verify_program_exact(p, pol)) P_best = std::move(pol);
        return true;
    };

    {
        auto p0 = post_cse_dce_program(p, P_best);
        try_commit_prog(p0);
        auto d0 = lift_program_to_dag(p, P_best);
        if (!d0.empty()) {
            auto dp = fast_algebraic_dag_polish(p, d0);
            auto sr = schedule_dag_to_48(p, dp, splitmix64(opts.seed ^ hash_puzzle_u64(p)), true);
            if (sr.valid) try_commit_prog(sr.program);
        }
    }

    // Check tiny / easy skip condition: max_target_bits <= 26 || cur_len <= 60
    int max_t_bits = 0;
    i64 max_target = 1;
    for (i64 t : p.targets) {
        max_t_bits = std::max(max_t_bits, bitlen64(t));
        max_target = std::max(max_target, t);
    }
    if (opts.skip_tiny && (max_t_bits <= 26 || static_cast<int>(P_best.size()) <= 60)) {
        return P_best;
    }

    FastRng rng(splitmix64(opts.seed ^ hash_puzzle_u64(p)));
    Engine1Context e1;
    Engine2Context e2;

    int stat_e1_commits = 0, stat_e2_commits = 0;
    int stat_e1_raw_wins = 0, stat_e2_raw_wins = 0;
    size_t stat_max_r2 = 0, stat_max_r3 = 0;
    int64_t stat_e1_build_ms = 0, stat_e1_mitm_ms = 0, stat_e2_build_ms = 0, stat_e2_mitm_ms = 0;

    // Helper: lift P_best -> D_cur, schedule to get pressure profile, analyze DAG
    auto refresh_state = [&](std::vector<DagNode>& D_cur, DagInfo& info,
                             DagPressureProfile& press) -> bool {
        D_cur = lift_program_to_dag(p, P_best);
        if (D_cur.empty()) return false;
        info = analyze_dag(p, D_cur);
        auto sr = schedule_dag_to_48(p, D_cur, rng.next(), true, false);
        if (sr.valid) {
            try_commit_prog(sr.program);
            press = compute_dag_pressure_profile(p, D_cur, sr.topo_order);
        } else {
            press = DagPressureProfile{};
        }
        return true;
    };

    // Helper: build best P_base (for Engine 2) covering kept_targets
    // Scores candidate P_base by (length, -surviving_starting_values, -distinct_final_regs)
    // so V_45 retains all starting_values & rich diverse values!
    auto build_p_base_for_kept = [&](const std::vector<DagNode>& d_base,
                                     const std::vector<i64>& kept_targets) -> std::vector<Instr> {
        Puzzle p_sub = p;
        p_sub.targets = kept_targets;
        std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());
        auto score_p_base = [&](const std::vector<Instr>& prog) -> std::tuple<int, int, int> {
            std::array<i64, 64> regs{};
            std::array<bool, 64> def{};
            if (!simulate_program_final_regs(p_sub, prog, regs, def)) return {INF_INT, 0, 0};
            std::unordered_set<i64> uniq;
            int sv_alive = 0;
            for (int r = 0; r < p.registers; ++r) {
                if (def[r] && uniq.insert(regs[r]).second) {
                    if (sv_set.count(regs[r])) ++sv_alive;
                }
            }
            return {static_cast<int>(prog.size()), -sv_alive, -static_cast<int>(uniq.size())};
        };

        std::vector<Instr> sliced = backward_slice_program_for_targets(p, P_best, kept_targets);
        bool ok_a = verify_program_exact(p_sub, sliced);
        auto sr = schedule_dag_to_48(p_sub, d_base, rng.next(), false, true);
        bool ok_b = sr.valid && verify_program_exact(p_sub, sr.program);
        if (ok_a && ok_b) {
            return (score_p_base(sr.program) < score_p_base(sliced)) ? sr.program : sliced;
        }
        if (ok_b) return sr.program;
        if (ok_a) return sliced;
        return {};
    };

    // Helper: polish & try committing a complete DAG candidate
    auto try_commit_dag = [&](const std::vector<DagNode>& cand_dag) -> bool {
        auto pr = prune_and_dedup_dag(p, cand_dag);
        if (pr.empty()) return false;
        pr = fast_algebraic_dag_polish(p, pr);
        if (pr.size() - p.starting_values.size() >= P_best.size()) return false;
        auto sr = schedule_dag_to_48(p, pr, rng.next(), true, false);
        if (sr.valid) return try_commit_prog(sr.program);
        return false;
    };

    // ========================================================================
    // Round 0: Full Heavy-Leaf Massive Sweep (all excl >= 4, or >= 3 on small)
    //   When > 10 heavy leaves exist (e.g. independent 60-bit puzzles), partition
    //   into 2 complementary halves so D_base & V_45 stay rich (~150+ nodes, 45 regs)
    //   instead of emptying D_base!
    // ========================================================================
    for (int r0_part = 0; r0_part < 2; ++r0_part) {
        std::vector<DagNode> D_cur;
        DagInfo info;
        DagPressureProfile press;
        if (!refresh_state(D_cur, info, press) || info.targets.empty() ||
            std::chrono::steady_clock::now() >= hard_deadline) {
            break;
        }
        const int min_excl = (P_best.size() <= 120 || info.targets.size() <= 12) ? 3 : 4;
        std::vector<int> all_heavy_k;
        for (size_t k = 0; k < info.targets.size(); ++k) {
            if (info.excl_cost[k] >= min_excl && info.tnode[k] >= info.n_sv) {
                all_heavy_k.push_back(static_cast<int>(k));
            }
        }
        if (all_heavy_k.empty()) break;
        // Only split Round 0 into 2 halves if dropping all heavy leaves empties D_base below 64 nodes!
        bool split_halves = false;
        if (all_heavy_k.size() > 10) {
            std::vector<int> all_seeds;
            all_seeds.reserve(all_heavy_k.size());
            for (int k : all_heavy_k) all_seeds.push_back(info.tnode[k]);
            std::vector<DagNode> chk_base;
            std::vector<i64> chk_m, chk_k;
            drop_nodes_and_prune(D_cur, info, all_seeds, chk_base, chk_m, chk_k);
            if (chk_base.size() < 64) split_halves = true;
        }
        if (r0_part == 1 && !split_halves) break;

        std::vector<int> drop_seeds;
        for (size_t idx = 0; idx < all_heavy_k.size(); ++idx) {
            if (!split_halves || static_cast<int>(idx & 1U) == r0_part) {
                drop_seeds.push_back(info.tnode[all_heavy_k[idx]]);
            }
        }
        if (drop_seeds.empty()) continue;

        {
            std::vector<DagNode> d_base;
            std::vector<i64> missing, kept;
            drop_nodes_and_prune(D_cur, info, drop_seeds, d_base, missing, kept);

            std::unordered_map<i64, int> t_excl;
            for (size_t k = 0; k < info.targets.size(); ++k) t_excl[info.targets[k]] = info.excl_cost[k];
            std::vector<i64> batch_targets = missing;
            std::vector<int> batch_budgets(missing.size());
            for (size_t i = 0; i < missing.size(); ++i) {
                batch_budgets[i] = std::max(0, t_excl[missing[i]] - 1);
            }

            // Engine 1: Massive Low-Pressure Value-DAG R2 (up to 20M)
            std::vector<std::vector<DagChainCand>> e1_topk;
            if (opts.enable_engine1 && std::chrono::steady_clock::now() < hard_deadline) {
                auto t0 = std::chrono::steady_clock::now();
                build_engine1_tables(p, d_base, &press, max_target, opts.r2_massive_cap,
                                     num_threads, ws, e1);
                auto t1 = std::chrono::steady_clock::now();
                stat_e1_build_ms += std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
                stat_max_r2 = std::max(stat_max_r2, ws.table_size);
                auto dl1 = std::min(hard_deadline,
                                    std::chrono::steady_clock::now() + std::chrono::milliseconds(2200));
                run_engine1_mitm(p, batch_targets, batch_budgets, ws, e1, num_threads, 4, dl1, e1_topk);
                auto t2 = std::chrono::steady_clock::now();
                stat_e1_mitm_ms += std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();
            }

            // Engine 2: Zero-Spill 45-Reg Massive R3 (up to 24M) — skip build if max_budget < 5 when E1 enabled!
            int max_b_bud = 0;
            for (int b : batch_budgets) max_b_bud = std::max(max_b_bud, b);
            std::vector<Engine2Cand> e2_best;
            std::vector<Instr> p_base;
            const int e2_min_bud = opts.enable_engine1 ? 5 : 3;
            if (opts.enable_engine2 && max_b_bud >= e2_min_bud && std::chrono::steady_clock::now() < hard_deadline) {
                auto t0 = std::chrono::steady_clock::now();
                p_base = build_p_base_for_kept(d_base, kept);
                if (!p_base.empty() &&
                    build_engine2_tables(p, p_base, max_target, opts.r3_massive_cap,
                                         num_threads, ws, e2)) {
                    auto t1 = std::chrono::steady_clock::now();
                    stat_e2_build_ms += std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
                    stat_max_r3 = std::max(stat_max_r3, ws.table_size);
                    auto dl2 = std::min(hard_deadline,
                                        std::chrono::steady_clock::now() + std::chrono::milliseconds(1800));
                    run_engine2_mitm(p, batch_targets, batch_budgets, ws, e2, num_threads, 4, dl2, e2_best);
                    auto t2 = std::chrono::steady_clock::now();
                    stat_e2_mitm_ms += std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();
                }
            }

            struct WinTarget {
                size_t bi;
                i64 T;
                int excl;
                int best_c;
                bool has_e1;
                bool has_e2;
            };
            std::vector<WinTarget> wins;
            for (size_t i = 0; i < batch_targets.size(); ++i) {
                int c1 = (i < e1_topk.size() && !e1_topk[i].empty()) ? e1_topk[i][0].cost : INF_INT;
                int c2 = (i < e2_best.size()) ? e2_best[i].cost : INF_INT;
                if (c1 < t_excl[batch_targets[i]]) ++stat_e1_raw_wins;
                if (c2 < t_excl[batch_targets[i]]) ++stat_e2_raw_wins;
                int bc = std::min(c1, c2);
                if (bc < t_excl[batch_targets[i]]) {
                    wins.push_back(WinTarget{i, batch_targets[i], t_excl[batch_targets[i]],
                                             bc, c1 < t_excl[batch_targets[i]], c2 < t_excl[batch_targets[i]]});
                }
            }

            if (!wins.empty()) {
                if (opts.enable_engine2 && !p_base.empty() && e2_best.size() == batch_targets.size()) {
                    bool all_e2 = true;
                    size_t tot_e2 = p_base.size();
                    for (size_t i = 0; i < batch_targets.size(); ++i) {
                        if (e2_best[i].cost >= INF_INT) { all_e2 = false; break; }
                        tot_e2 += e2_best[i].instrs.size();
                    }
                    if (all_e2 && tot_e2 < P_best.size()) {
                        std::vector<Instr> full_p = p_base;
                        full_p.reserve(tot_e2);
                        for (size_t i = 0; i < batch_targets.size(); ++i) {
                            full_p.insert(full_p.end(), e2_best[i].instrs.begin(), e2_best[i].instrs.end());
                        }
                        if (try_commit_prog(full_p)) ++stat_e2_commits;
                    }
                }

                std::sort(wins.begin(), wins.end(), [](const WinTarget& a, const WinTarget& b) {
                    int sa = a.excl - a.best_c, sb = b.excl - b.best_c;
                    if (sa != sb) return sa > sb;
                    return a.T < b.T;
                });
                {
                    std::vector<int> win_seeds;
                    for (const auto& w : wins) {
                        for (size_t k = 0; k < info.targets.size(); ++k) {
                            if (info.targets[k] == w.T && info.tnode[k] >= info.n_sv) {
                                win_seeds.push_back(info.tnode[k]);
                            }
                        }
                    }
                    std::vector<DagNode> d_win;
                    std::vector<i64> m_win, k_win;
                    drop_nodes_and_prune(D_cur, info, win_seeds, d_win, m_win, k_win);
                    bool ok_all = true;
                    for (const auto& w : wins) {
                        int c1 = w.has_e1 ? e1_topk[w.bi][0].cost : INF_INT;
                        int c2 = w.has_e2 ? e2_best[w.bi].cost : INF_INT;
                        const auto& steps = (c1 <= c2) ? e1_topk[w.bi][0].steps : e2_best[w.bi].steps;
                        if (!append_chain_to_dag(p, d_win, steps)) { ok_all = false; break; }
                    }
                    if (ok_all && try_commit_dag(d_win)) {
                        ++stat_e1_commits;
                    }
                }

                for (const auto& w : wins) {
                    std::vector<DagNode> D_now;
                    DagInfo info_now;
                    DagPressureProfile pr_now;
                    if (!refresh_state(D_now, info_now, pr_now)) break;
                    int t_nd = -1;
                    for (size_t k = 0; k < info_now.targets.size(); ++k) {
                        if (info_now.targets[k] == w.T) { t_nd = info_now.tnode[k]; break; }
                    }
                    if (t_nd < info_now.n_sv) continue;

                    std::vector<DagNode> d_sub;
                    std::vector<i64> m_sub, k_sub;
                    drop_nodes_and_prune(D_now, info_now, {t_nd}, d_sub, m_sub, k_sub);
                    if (m_sub.size() != 1 || m_sub[0] != w.T) continue;

                    if (w.has_e2) {
                        std::vector<Instr> p_minus = backward_slice_program_for_targets(p, P_best, k_sub);
                        if (p_minus.size() + e2_best[w.bi].steps.size() < P_best.size()) {
                            std::vector<Instr> cand_p;
                            if (append_e2_steps_zero_spill(p, p_minus, {{w.T, e2_best[w.bi].steps}}, cand_p) &&
                                try_commit_prog(cand_p)) {
                                ++stat_e2_commits;
                                continue;
                            }
                        }
                        std::vector<DagNode> d_try = d_sub;
                        if (append_chain_to_dag(p, d_try, e2_best[w.bi].steps) && try_commit_dag(d_try)) {
                            ++stat_e2_commits;
                            continue;
                        }
                    }

                    if (w.has_e1) {
                        std::vector<Instr> p_minus = backward_slice_program_for_targets(p, P_best, k_sub);
                        for (const auto& cand : e1_topk[w.bi]) {
                            // Try direct zero-spill append onto P_minus first if all leaf inputs are live!
                            if (p_minus.size() + cand.steps.size() < P_best.size()) {
                                std::vector<Instr> cand_p;
                                if (append_e2_steps_zero_spill(p, p_minus, {{w.T, cand.steps}}, cand_p) &&
                                    try_commit_prog(cand_p)) {
                                    ++stat_e1_commits;
                                    break;
                                }
                            }
                            std::vector<DagNode> d_try = d_sub;
                            if (append_chain_to_dag(p, d_try, cand.steps) && try_commit_dag(d_try)) {
                                ++stat_e1_commits;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    // ========================================================================
    // Rounds 1..R: Alternating Locked-Target Unfreezing & Heavy-Cluster Ruin
    // ========================================================================
    const int num_rounds = std::max(0, opts.rounds);
    int last_imp_round = 0;
    for (int r = 1; r <= num_rounds; ++r) {
        auto now_r = std::chrono::steady_clock::now();
        if (now_r >= hard_deadline) break;
        if (P_best.size() <= 1) break;
        // Adaptive early exit after round 2 if > 1.6s elapsed with no recent improvement
        if (r >= 3 && (r - last_imp_round) >= 2 &&
            std::chrono::duration<double>(now_r - start_tp).count() >= 1.6) {
            break;
        }
        const size_t len_before_round = P_best.size();

        std::vector<DagNode> D_cur;
        DagInfo info;
        DagPressureProfile press;
        if (!refresh_state(D_cur, info, press)) break;
        if (info.targets.empty()) break;

        std::vector<int> drop_seeds;
        const bool locked_round = (r % 2 == 1);

        if (locked_round) {
            // Locked-Target Batch Ruin: pick 1 tight locked target / backbone cone (2..6 targets)
            // on r == 1 (highest commit rate on shared/mixed!) and 1..2 cones (up to 10) on r >= 3!
            struct LockCand {
                int score;
                int node;
                int aff;
            };
            std::vector<LockCand> lcands;
            for (size_t k = 0; k < info.targets.size(); ++k) {
                int nd = info.tnode[k];
                if (nd < info.n_sv) continue;
                int aff = info.node_aff_count[nd];
                if (info.excl_cost[k] == 0 && aff >= 2 && aff <= 6) {
                    int sc = (info.N - nd) * 4 + bitlen64(info.targets[k]) * 3 + rng.randint(0, 25);
                    lcands.push_back(LockCand{sc, nd, aff});
                }
            }
            for (int u = info.n_sv; u < info.N; ++u) {
                if (info.node_to_target[u] < 0 && info.node_aff_count[u] >= 2 && info.node_aff_count[u] <= 6) {
                    int sc = (info.N - u) * 3 + static_cast<int>(info.consumers[u].size()) * 8 + rng.randint(0, 25);
                    lcands.push_back(LockCand{sc, u, info.node_aff_count[u]});
                }
            }
            std::sort(lcands.begin(), lcands.end(),
                      [](const LockCand& a, const LockCand& b) { return a.score > b.score; });

            const size_t max_cones = (r == 1) ? 1 : 2;
            const int max_aff = (r == 1) ? 6 : 10;
            u128 covered_mask = 0;
            int total_aff = 0;
            for (const auto& lc : lcands) {
                u128 nm = covered_mask | info.reach_mask[lc.node];
                int n_aff = popcount128(nm);
                if (n_aff <= max_aff && n_aff > total_aff) {
                    drop_seeds.push_back(lc.node);
                    covered_mask = nm;
                    total_aff = n_aff;
                    if (drop_seeds.size() >= max_cones) break;
                }
            }
        }

        if (drop_seeds.empty()) {
            // Worst-Target-Cluster Ruin: K = 6..10 heaviest targets
            int K = std::min<int>(static_cast<int>(info.targets.size()), rng.randint(6, 10));
            std::vector<std::pair<int, int>> ranked;
            for (size_t k = 0; k < info.targets.size(); ++k) {
                int nd = info.tnode[k];
                if (nd < info.n_sv) continue;
                int w = info.excl_cost[k] * 12 + bitlen64(info.targets[k]) + rng.randint(0, 18);
                ranked.push_back({w, nd});
            }
            std::sort(ranked.begin(), ranked.end(), std::greater<>());
            u128 mask = 0;
            for (auto [w, nd] : ranked) {
                (void)w;
                u128 nm = mask | info.reach_mask[nd];
                int na = popcount128(nm);
                if (na <= 12 && na > popcount128(mask)) {
                    drop_seeds.push_back(nd);
                    mask = nm;
                    if (na >= K) break;
                }
            }
        }
        if (drop_seeds.empty()) continue;

        std::vector<DagNode> d_base;
        std::vector<i64> missing, kept;
        drop_nodes_and_prune(D_cur, info, drop_seeds, d_base, missing, kept);
        if (missing.empty()) continue;

        const int removed_ops = static_cast<int>(D_cur.size() - d_base.size());
        if (removed_ops <= 1) continue;
        // Tight per-target MITM budgets for fast, high-signal Rounds 1..R!
        const int avg_per_t = std::max(3, (removed_ops + static_cast<int>(missing.size()) - 1) /
                                              static_cast<int>(missing.size()));
        const int e1_bud = std::min(std::min(8, avg_per_t + 1), removed_ops - 1);
        const int e2_bud = std::min(std::min(9, avg_per_t + 2), removed_ops - 1);
        std::vector<int> e1_budgets(missing.size(), e1_bud);
        std::vector<int> e2_budgets(missing.size(), e2_bud);

        // Amortized Engine 1 + Engine 2 on destroyed batch C!
        const int r_divs = (r <= 2) ? 1 : 0;
        std::vector<std::vector<DagChainCand>> e1_topk;
        if (opts.enable_engine1 && std::chrono::steady_clock::now() < hard_deadline) {
            build_engine1_tables(p, d_base, &press, max_target, opts.r2_massive_cap,
                                 num_threads, ws, e1);
            stat_max_r2 = std::max(stat_max_r2, ws.table_size);
            auto dl1 = std::min(hard_deadline,
                                std::chrono::steady_clock::now() + std::chrono::milliseconds(350));
            run_engine1_mitm(p, missing, e1_budgets, ws, e1, num_threads, r_divs, dl1, e1_topk);
        }

        std::vector<Engine2Cand> e2_best;
        std::vector<Instr> p_base;
        const bool run_e2_round = opts.enable_engine2 && e2_bud >= 6 &&
                                  (r == 1 || (r == 2 && press.peak_live >= p.registers - 1) || !opts.enable_engine1);
        if (run_e2_round && std::chrono::steady_clock::now() < hard_deadline) {
            p_base = build_p_base_for_kept(d_base, kept);
            if (!p_base.empty() &&
                build_engine2_tables(p, p_base, max_target, opts.r3_massive_cap,
                                     num_threads, ws, e2)) {
                stat_max_r3 = std::max(stat_max_r3, ws.table_size);
                auto dl2 = std::min(hard_deadline,
                                    std::chrono::steady_clock::now() + std::chrono::milliseconds(350));
                run_engine2_mitm(p, missing, e2_budgets, ws, e2, num_threads, r_divs, dl2, e2_best);
            }
        }

        // Strategy A: Direct zero-spill Engine 2 batch commit if all missing targets covered!
        if (opts.enable_engine2 && !p_base.empty() && e2_best.size() == missing.size()) {
            bool all_e2 = true;
            size_t tot_len = p_base.size();
            for (size_t i = 0; i < missing.size(); ++i) {
                if (e2_best[i].cost >= INF_INT) { all_e2 = false; break; }
                tot_len += e2_best[i].instrs.size();
            }
            if (all_e2 && tot_len < P_best.size()) {
                std::vector<Instr> full_p = p_base;
                full_p.reserve(tot_len);
                for (size_t i = 0; i < missing.size(); ++i) {
                    full_p.insert(full_p.end(), e2_best[i].instrs.begin(), e2_best[i].instrs.end());
                }
                if (try_commit_prog(full_p)) ++stat_e2_commits;
            }
        }

        // Strategy B: Greedy Intermediate Harvesting DAG Rebuild (Engine 1 + Engine 2 + fast beam fallback!)
        // Try ordering 0 (cheapest MITM first) and ordering 1 (ascending) if fast!
        for (int ord_mode = 0; ord_mode < 2; ++ord_mode) {
            if (std::chrono::steady_clock::now() >= hard_deadline) break;
            std::vector<size_t> order(missing.size());
            std::iota(order.begin(), order.end(), 0);
            auto best_mitm_cost = [&](size_t i) -> int {
                int c1 = (i < e1_topk.size() && !e1_topk[i].empty()) ? e1_topk[i][0].cost : INF_INT;
                int c2 = (i < e2_best.size()) ? e2_best[i].cost : INF_INT;
                return std::min(c1, c2);
            };
            if (ord_mode == 0) {
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    int ca = best_mitm_cost(a), cb = best_mitm_cost(b);
                    if (ca != cb) return ca < cb;
                    return missing[a] < missing[b];
                });
            } else {
                std::sort(order.begin(), order.end(),
                          [&](size_t a, size_t b) { return missing[a] < missing[b]; });
            }

            std::vector<DagNode> d_cand = d_base;
            std::unordered_set<i64> cur_vals;
            cur_vals.reserve(d_cand.size() * 2 + 64);
            for (const auto& dn : d_cand) cur_vals.insert(static_cast<i64>(dn.val));

            bool ok_rebuild = true;
            const int max_new_total = static_cast<int>(P_best.size()) -
                                      static_cast<int>(d_base.size() - p.starting_values.size()) - 1;
            int used_new = 0;
            int beam_calls = 0;

            for (size_t idx_pos = 0; idx_pos < order.size(); ++idx_pos) {
                size_t bi = order[idx_pos];
                i64 T = missing[bi];
                if (cur_vals.count(T)) continue;

                int rem_budget = max_new_total - used_new;
                if (rem_budget <= 0) { ok_rebuild = false; break; }

                std::vector<RepairStep> best_steps;
                int best_c = rem_budget + 1;

                if (bi < e1_topk.size() && !e1_topk[bi].empty()) {
                    std::vector<RepairStep> clean;
                    int c = finalize_and_verify_chain(cur_vals, T, p.value_limit, e1_topk[bi][0].steps, clean);
                    if (c < best_c) { best_c = c; best_steps = std::move(clean); }
                }
                if (bi < e2_best.size() && e2_best[bi].cost < INF_INT) {
                    std::vector<RepairStep> clean;
                    int c = finalize_and_verify_chain(cur_vals, T, p.value_limit, e2_best[bi].steps, clean);
                    if (c < best_c) { best_c = c; best_steps = std::move(clean); }
                }

                // Fast beam fallback ONLY when uncovered (or <= 3 beam calls for high-cost targets)
                if (opts.enable_beam && (best_c > rem_budget || (best_c >= 5 && beam_calls < 3))) {
                    ++beam_calls;
                    int b_bud = std::min(rem_budget, best_c - 1);
                    if (b_bud >= 1) {
                        auto bdl = std::min(hard_deadline,
                                            std::chrono::steady_clock::now() + std::chrono::milliseconds(35));
                        std::vector<RepairStep> bsteps;
                        if (fast_beam_repair_target(p, d_cand, T, b_bud, std::min(opts.beam_w, 250), bdl, bsteps)) {
                            int bc = static_cast<int>(bsteps.size());
                            if (bc < best_c) { best_c = bc; best_steps = std::move(bsteps); }
                        }
                    }
                }

                if (best_c > rem_budget) { ok_rebuild = false; break; }
                size_t before_sz = d_cand.size();
                if (!append_chain_to_dag(p, d_cand, best_steps)) { ok_rebuild = false; break; }
                for (size_t k = before_sz; k < d_cand.size(); ++k) {
                    cur_vals.insert(static_cast<i64>(d_cand[k].val));
                }
                used_new += static_cast<int>(d_cand.size() - before_sz);
            }

            if (ok_rebuild && try_commit_dag(d_cand)) {
                ++stat_e1_commits;
                break;
            }
            if (ord_mode == 0 && !ok_rebuild && beam_calls >= 3) break;
        }
        if (P_best.size() < len_before_round) last_imp_round = r;
    }

    if (opts.debug_stats) {
        std::cerr << "[massive_mitm] " << p.id << ": " << input_prog.size() << " -> " << P_best.size()
                  << " | e1_raw=" << stat_e1_raw_wins << " e1_c=" << stat_e1_commits
                  << " e2_raw=" << stat_e2_raw_wins << " e2_c=" << stat_e2_commits
                  << " | r2=" << stat_max_r2 << " r3=" << stat_max_r3
                  << " | e2(nv=" << e2.v_vals.size() << ",nr1=" << e2.r1_vals.size()
                  << ",nr2=" << e2.r2_vals.size() << ")"
                  << " | r0_ms(e1b=" << stat_e1_build_ms << ",e1m=" << stat_e1_mitm_ms
                  << ",e2b=" << stat_e2_build_ms << ",e2m=" << stat_e2_mitm_ms << ")\n";
    }

    if (!verify_program_exact(p, P_best) || P_best.size() > input_prog.size()) {
        return input_prog;
    }
    return P_best;
}

// ============================================================================
// 11. Strict JSONL Parser & Serializer + Main Sequential-Outer / Parallel-Inner
// ============================================================================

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
    if (s[pos] == '-') { neg = true; ++pos; }
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
    u64 v = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        v = v * 10ULL + static_cast<u64>(s[pos++] - '0');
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
    if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
    while (pos < s.size()) {
        i64 v = 0;
        if (!parse_i64(s, pos, v)) return false;
        out.push_back(v);
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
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
    if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
    while (pos < s.size()) {
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != '[') return false;
        ++pos;
        std::string op_str;
        i64 ri = 0, rj = 0, rd = 0;
        if (!parse_string(s, pos, op_str)) return false;
        skip_ws(s, pos); if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_i64(s, pos, ri)) return false;
        skip_ws(s, pos); if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_i64(s, pos, rj)) return false;
        skip_ws(s, pos); if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_i64(s, pos, rd)) return false;
        skip_ws(s, pos); if (pos >= s.size() || s[pos++] != ']') return false;

        uint8_t op = 255;
        if (op_str == "+") op = OP_ADD;
        else if (op_str == "-") op = OP_SUB;
        else if (op_str == "*") op = OP_MUL;
        else if (op_str == "/") op = OP_DIV;
        if (op > 3) return false;
        out.push_back(Instr{op, static_cast<uint8_t>(ri), static_cast<uint8_t>(rj), static_cast<uint8_t>(rd)});
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
        return false;
    }
    return false;
}

static void skip_json_value(const std::string& s, size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) return;
    char c = s[pos];
    if (c == '"') { std::string tmp; parse_string(s, pos, tmp); }
    else if (c == '[' || c == '{') {
        char open = c, close = (c == '[') ? ']' : '}';
        int depth = 0; bool in_str = false;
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

static bool parse_input_json(const std::string& line, Puzzle& p, std::vector<Instr>& prog) {
    size_t pos = 0;
    skip_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos;
    p = Puzzle{};
    prog.clear();
    while (pos < line.size()) {
        skip_ws(line, pos);
        if (pos < line.size() && line[pos] == '}') { ++pos; return true; }
        std::string key;
        if (!parse_string(line, pos, key)) return false;
        skip_ws(line, pos);
        if (pos >= line.size() || line[pos++] != ':') return false;
        if (key == "id") { if (!parse_string(line, pos, p.id)) return false; }
        else if (key == "starting_values") { if (!parse_i64_array(line, pos, p.starting_values)) return false; }
        else if (key == "targets") { if (!parse_i64_array(line, pos, p.targets)) return false; }
        else if (key == "value_limit") { if (!parse_i64(line, pos, p.value_limit)) return false; }
        else if (key == "registers") { i64 r = 48; if (!parse_i64(line, pos, r)) return false; p.registers = static_cast<int>(r); }
        else if (key == "program") { if (!parse_program_array(line, pos, prog)) return false; }
        else { skip_json_value(line, pos); }
        skip_ws(line, pos);
        if (pos < line.size() && line[pos] == ',') { ++pos; continue; }
        if (pos < line.size() && line[pos] == '}') { ++pos; return true; }
        return false;
    }
    return false;
}

static std::string escape_json_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else out.push_back(c);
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

    MassiveOpts opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--rounds" && i + 1 < argc) {
            opts.rounds = std::atoi(argv[++i]);
        } else if (arg == "--time-per-puzzle" && i + 1 < argc) {
            opts.time_per_puzzle = std::atof(argv[++i]);
        } else if (arg == "--r2-massive-cap" && i + 1 < argc) {
            opts.r2_massive_cap = std::max(1024, std::atoi(argv[++i]));
        } else if (arg == "--r3-massive-cap" && i + 1 < argc) {
            opts.r3_massive_cap = std::max(1024, std::atoi(argv[++i]));
        } else if (arg == "--table-cap" && i + 1 < argc) {
            int c = std::max(1024, std::atoi(argv[++i]));
            opts.r2_massive_cap = c;
            opts.r3_massive_cap = c;
        } else if (arg == "--beam-w" && i + 1 < argc) {
            opts.beam_w = std::max(32, std::atoi(argv[++i]));
        } else if (arg == "--threads" && i + 1 < argc) {
            opts.num_threads = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--seed" && i + 1 < argc) {
            opts.seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--no-engine1") {
            opts.enable_engine1 = false;
        } else if (arg == "--no-engine2") {
            opts.enable_engine2 = false;
        } else if (arg == "--no-beam") {
            opts.enable_beam = false;
        } else if (arg == "--no-skip-tiny") {
            opts.skip_tiny = false;
        } else if (arg == "--test-roundtrip") {
            opts.test_roundtrip = true;
        } else if (arg == "--debug-stats") {
            opts.debug_stats = true;
        }
    }

    std::vector<Puzzle> puzzles;
    std::vector<std::vector<Instr>> input_progs;
    std::string line;
    while (std::getline(std::cin, line)) {
        size_t pos = 0;
        skip_ws(line, pos);
        if (pos >= line.size()) continue;
        Puzzle p;
        std::vector<Instr> prog;
        if (!parse_input_json(line, p, prog)) {
            std::cerr << "Failed to parse JSON line: " << line << "\n";
            return 1;
        }
        puzzles.push_back(std::move(p));
        input_progs.push_back(std::move(prog));
    }

    const size_t N = puzzles.size();
    if (opts.test_roundtrip) {
        for (size_t idx = 0; idx < N; ++idx) {
            auto dag = lift_program_to_dag(puzzles[idx], input_progs[idx]);
            auto sr = schedule_dag_to_48(puzzles[idx], dag, splitmix64(opts.seed ^ idx), true, false);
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

    int num_threads = 1;
#ifdef _OPENMP
    num_threads = (opts.num_threads > 0)
                      ? std::min(opts.num_threads, SharedMassiveWorkspace::MAX_THREADS)
                      : std::min(omp_get_max_threads(), SharedMassiveWorkspace::MAX_THREADS);
#endif

    // ONE reusable shared workspace across ALL puzzles (< 450 MB total process RAM!)
    SharedMassiveWorkspace ws;
    ws.init_capacity(static_cast<size_t>(std::max(opts.r2_massive_cap, opts.r3_massive_cap)));

    // Sequential outer loop over puzzles; OpenMP parallelism runs INSIDE each puzzle!
    for (size_t idx = 0; idx < N; ++idx) {
        std::vector<Instr> best =
            optimize_massive_mitm(puzzles[idx], input_progs[idx], opts, ws, num_threads);
        std::string out = "{\"id\":\"" + escape_json_str(puzzles[idx].id) +
                          "\",\"program\":" + serialize_program_json(best) + "}\n";
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    std::cout.flush();
    return 0;
}
