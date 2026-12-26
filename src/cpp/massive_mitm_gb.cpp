// GB-Scale Shared-Memory Parallel Massive-MITM + Super-Cluster v3 Engine
// (`cpp_massive_mitm_gb` -> `bin/massive_mitm_gb.exe`)
// Santa 2026 - The Elf Calculator
//
// Key upgrades in v3 (2026-12-26):
//   1. Internal 1-Exit Shared-Core Cone MITM (`core_1exit`, Cycle-Free `V_non_desc(u)`):
//      - Exact PostDomCone analysis for strictly internal shared_core nodes (non-start,
//        non-target, reach >= 2, dom_gain >= 4) with O(1) 384-node forbidden bitmask.
//      - Zero-rebuild shared V_all R_1/R_2/E1_R3 table reuse with earliest-step collision
//        preference + targeted collision-free Mini-R_2 fallback (<= 140 nodes, < 8 ms)
//        for top-4 largest cones (dom_gain >= 5) with 0 strict shared-table hits.
//      - Register-aware Top-K (K=4) ranking by (cost, dead_before_peak_pulls, max_span_ext)
//        + embedded dag_scheduler v2 compilation.
//   2. Balanced (2+2) 5-Op MITM Probe (`bal_r2r2`: `R_2_probe op R_2 = T`):
//      - Compact deduplicated R_2_probe slice (<= 16,384 entries) probed across all 5+
//        exact ops (+, -, rev-, *, /) on both internal cones (dom_gain >= 5) and leaf
//        targets (excl >= 5), with O(1) forbidden-operand checks.
//   3. Neutral Core-Swap Kick (`delta == 0`) & Diverse Core Basin Archiving:
//      - Archives valid == best_len (or best_len+1 with strictly lower peak_live/steps_at_48)
//        core-cone rewrites replacing >= 3 distinct non-start values (<= 6 basins/puzzle),
//        and accepts 1 neutral delta==0 core-cone swap into P_work after 0-improvement rounds.
//
// Compile with:
//   g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra src/cpp/massive_mitm_gb.cpp -o bin/massive_mitm_gb.exe

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

struct MmgbOpts {
    int rounds = 4;
    double time_per_puzzle = 12.0;
    double max_ram_gb = 6.5;
    size_t r2_cap = 24000000ULL;
    size_t r3_cap = 64000000ULL;
    size_t r4_cap = 220000000ULL;
    int beam_w = 400;
    int num_threads = 0;  // 0 = auto min(omp_get_max_threads(), 16)
    u64 seed = 42ULL;
    bool enable_engine1 = true;
    bool enable_engine2 = true;
    bool enable_r4 = true;
    bool enable_cluster_ruin = true;
    bool enable_core_1exit = true;
    bool enable_bal_r2r2 = true;
    bool enable_beam = true;
    bool skip_tiny = true;
    bool test_roundtrip = false;
    bool debug_stats = false;
    std::string export_basins_path;
};

struct SafeMemPlan {
    size_t max_ram_bytes = 0;
    size_t table_budget_bytes = 0;
    size_t eff_r2_cap = 0;
    size_t eff_r3_cap = 0;
    size_t eff_r4_cap = 0;
    size_t lsd_max = 524288ULL;
    int sort_threads = 8;
};

static double get_process_peak_ram_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
    return 0.0;
#endif
}

static SafeMemPlan compute_safe_mem_plan(const MmgbOpts& opts, int num_threads) {
    SafeMemPlan plan;
    const double clamped_gb = std::max(0.08, std::min(opts.max_ram_gb, 24.0));
    plan.max_ram_bytes = static_cast<size_t>(clamped_gb * 1024.0 * 1024.0 * 1024.0);

    // Keep sort scratch strictly bounded (<= 512 MB total, and much smaller under tight --max-ram-gb)
    plan.sort_threads = std::max(1, std::min(num_threads, 8));
    if (plan.max_ram_bytes < 512ULL * 1024ULL * 1024ULL) {
        plan.sort_threads = std::min(plan.sort_threads, 4);
        plan.lsd_max = 131072ULL;  // ~1.7 MB/thread -> <= 7 MB
    } else if (plan.max_ram_bytes < 1536ULL * 1024ULL * 1024ULL) {
        plan.sort_threads = std::min(plan.sort_threads, 6);
        plan.lsd_max = 262144ULL;  // ~3.5 MB/thread -> <= 21 MB
    } else {
        plan.lsd_max = 524288ULL;  // ~7.0 MB/thread -> <= 56 MB
    }

    const size_t sort_scratch_bytes =
        static_cast<size_t>(plan.sort_threads) * (plan.lsd_max * 13ULL + 65536ULL * 4ULL);
    // Maps, blooms, E2 R1/R2 arrays, bucket buffers, code/stack
    const size_t fixed_overhead_bytes =
        (plan.max_ram_bytes < 256ULL * 1024ULL * 1024ULL)
            ? (36ULL * 1024ULL * 1024ULL)
            : (96ULL * 1024ULL * 1024ULL);

    const size_t reserved = fixed_overhead_bytes + sort_scratch_bytes;
    const size_t avail = (plan.max_ram_bytes > reserved + 8ULL * 1024ULL * 1024ULL)
                             ? (plan.max_ram_bytes - reserved)
                             : (8ULL * 1024ULL * 1024ULL);
    // Keep 15% safety headroom for allocator fragmentation & STL slack
    plan.table_budget_bytes = static_cast<size_t>(static_cast<double>(avail) * 0.85);
    if (plan.table_budget_bytes < 4ULL * 1024ULL * 1024ULL) {
        plan.table_budget_bytes = 4ULL * 1024ULL * 1024ULL;
    }

    size_t r2 = std::max<size_t>(4096ULL, opts.r2_cap);
    size_t r3 = std::max<size_t>(4096ULL, opts.r3_cap);
    size_t r4 = opts.enable_r4 ? std::max<size_t>(4096ULL, opts.r4_cap) : 0ULL;

    // Engine 2 holds R_3 (12B/entry) and R_4 (13B/entry) simultaneously!
    const u128 need_e2 = static_cast<u128>(r3) * 12ULL + static_cast<u128>(r4) * 13ULL;
    if (need_e2 > static_cast<u128>(plan.table_budget_bytes)) {
        double scale = static_cast<double>(plan.table_budget_bytes) / static_cast<double>(need_e2);
        r3 = std::max<size_t>(4096ULL, static_cast<size_t>(std::floor(static_cast<double>(r3) * scale)));
        if (opts.enable_r4) {
            r4 = std::max<size_t>(4096ULL, static_cast<size_t>(std::floor(static_cast<double>(r4) * scale)));
        }
        // Final strict clamp so r3*12 + r4*13 <= table_budget_bytes
        while (static_cast<u128>(r3) * 12ULL + static_cast<u128>(r4) * 13ULL >
               static_cast<u128>(plan.table_budget_bytes)) {
            if (r4 > 4096ULL) r4 = (r4 * 9ULL) / 10ULL;
            else if (r3 > 4096ULL) r3 = (r3 * 9ULL) / 10ULL;
            else break;
        }
    }

    // Engine 1 holds E1_R2 (12B) + optional stratified E1_R3 (13B, capped <= r4)
    if (static_cast<u128>(r2) * 12ULL > static_cast<u128>(plan.table_budget_bytes)) {
        r2 = std::max<size_t>(4096ULL, plan.table_budget_bytes / 12ULL);
    }

    plan.eff_r2_cap = r2;
    plan.eff_r3_cap = r3;
    plan.eff_r4_cap = r4;
    return plan;
}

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

static inline int popcount64(u64 m) {
    return __builtin_popcountll(m);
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

static inline i64 gcd_i64(i64 a, i64 b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        i64 t = a % b;
        a = b;
        b = t;
    }
    return a;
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
        i64 res = 0;
        if (!eval_op_safe(ins.op, regs[ins.i], regs[ins.j], p.value_limit, res)) return false;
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

static std::vector<i64> extract_chronological_anchor_values(const Puzzle& p,
                                                            const std::vector<Instr>& prog) {
    std::vector<i64> out;
    const int R = p.registers;
    if (R <= 0 || R > 64 || static_cast<int>(p.starting_values.size()) > R) return out;
    std::array<i64, 64> regs{};
    std::array<bool, 64> def{};
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        regs[i] = p.starting_values[i];
        def[i] = true;
    }
    out.reserve(prog.size());
    for (const Instr& ins : prog) {
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return {};
        if (!def[ins.i] || !def[ins.j]) return {};
        i64 res = 0;
        if (!eval_op_safe(ins.op, regs[ins.i], regs[ins.j], p.value_limit, res)) return {};
        regs[ins.d] = res;
        def[ins.d] = true;
        out.push_back(res);
    }
    return out;
}

// ============================================================================
// 2. Program SSA CSE + Backward DCE, Slicing & Program <-> Value-DAG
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
    for (int iter = 0; iter < 3; ++iter) {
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
        bool improved = false;
        if (cand.size() < cur.size() && verify_program_exact(p, cand)) {
            cur = std::move(cand);
            improved = true;
        }
        std::vector<Instr> dced = run_dce(cur);
        if (dced.size() < cur.size()) {
            cur = std::move(dced);
            improved = true;
        }
        if (!improved) break;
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
// 3. Integrated `dag_scheduler v2` 48-Register Compiler:
//    - Stage 1 Fast Greedy + Stage 2 Multi-Heuristic
//    - 4 Deterministic Incumbent-Anchored Priority Trials (with ancestor propagation)
//    - Stage 2.5 Squeeze + Stage 2.6 Bottleneck-Window Local Search (<= 8 ms cap)
//    - Stage 2.8 Upgraded <= 4-Clone Rematerialization (also seeding anchor_best_order)
//    - Min-Recompute Spill Fallback + SSA CSE/DCE + Lazy Register Preservation option
// ============================================================================

struct ScheduleResult {
    bool valid = false;
    std::vector<Instr> program;
    std::vector<int> topo_order;
    int peak_live = 0;
    bool used_spill = false;
    bool used_anchor = false;
    int remat_clones = 0;
};

struct Stage2Diag {
    int best_peak = INF_INT;
    std::vector<int> best_order;
    std::vector<int> second_best_order;
    int anchor_best_peak = INF_INT;
    std::vector<int> anchor_best_order;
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
                for (int r = 0; r < R; ++r) {
                    if (!reg_ever_used[r] && node_in_reg[r] == -1) {
                        dst = r;
                        break;
                    }
                }
                if (dst == -1) {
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

static ScheduleResult schedule_dag_stage2_core(const Puzzle& p, const std::vector<DagNode>& dag,
                                               u64 rng_seed, int max_trials, bool allow_spill,
                                               bool preserve_dead_vals,
                                               const std::vector<i64>& anchor_values,
                                               Stage2Diag* diag_out = nullptr) {
    ScheduleResult out;
    if (dag.empty()) return out;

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
    std::vector<int> best_order, second_best_order;
    int anchor_best_peak = INF_INT;
    std::vector<int> anchor_best_order;
    std::vector<int> pull_order, dfs_heavy_order;
    std::vector<Instr> cand_prog;

    auto try_order = [&](const std::vector<int>& ord, bool is_anchor = false) -> bool {
        if (static_cast<int>(ord.size()) != M) return false;
        int pk = emit_order_no_spill(p, dag, ord, init_rem_consumers, preserve_dead_vals, cand_prog);
        if (is_anchor && pk < anchor_best_peak) {
            anchor_best_peak = pk;
            anchor_best_order = ord;
        }
        if (pk < best_peak) {
            if (!best_order.empty()) second_best_order = best_order;
            best_peak = pk;
            best_order = ord;
        } else if (second_best_order.empty() && ord != best_order) {
            second_best_order = ord;
        }
        if (pk <= R && verify_program_exact(p, cand_prog)) {
            out.valid = true;
            out.program = std::move(cand_prog);
            out.topo_order = ord;
            out.peak_live = pk;
            out.used_spill = false;
            out.used_anchor = is_anchor;
            return true;
        }
        return false;
    };

    FastRng rng(rng_seed ^ splitmix64(static_cast<u64>(N * 131 + p.targets.size())));
    if (try_order(build_greedy_order(0, rng, 0.0))) return out;
    dfs_heavy_order = build_dfs_order(true);
    if (try_order(dfs_heavy_order)) return out;
    pull_order = build_greedy_order(1, rng, 0.0);
    if (try_order(pull_order)) return out;
    if (try_order(build_dfs_order(false))) return out;
    if (try_order(build_greedy_order(2, rng, 0.0))) return out;
    {
        std::vector<int> chrono_ord(M);
        std::iota(chrono_ord.begin(), chrono_ord.end(), n_sv);
        if (try_order(chrono_ord)) return out;
    }

    // Incumbent-Anchored Schedule Trials (4 deterministic anchor-guided orders BEFORE random trials)
    if (!anchor_values.empty()) {
        std::unordered_map<uint64_t, int> val_to_apos;
        val_to_apos.reserve(anchor_values.size() * 2 + 16);
        for (size_t idx = 0; idx < anchor_values.size(); ++idx) {
            uint64_t av = static_cast<uint64_t>(anchor_values[idx]);
            if (val_to_apos.find(av) == val_to_apos.end()) {
                val_to_apos[av] = static_cast<int>(idx);
            }
        }
        std::vector<int> anchor_pos(N, INF_INT);
        int matched_anchors = 0;
        for (int u = n_sv; u < N; ++u) {
            auto it = val_to_apos.find(dag[u].val);
            if (it != val_to_apos.end()) {
                anchor_pos[u] = it->second;
                ++matched_anchors;
            }
        }
        if (matched_anchors > 0) {
            for (int u = N - 1; u >= n_sv; --u) {
                if (anchor_pos[u] == INF_INT) {
                    int min_c = INF_INT;
                    for (int c : consumers[u]) {
                        if (anchor_pos[c] < min_c) min_c = anchor_pos[c];
                    }
                    if (min_c < INF_INT) anchor_pos[u] = min_c;
                }
            }
            auto build_anchor_order = [&](int amode) -> std::vector<int> {
                std::vector<int> indeg(N, 0), rem_c = init_rem_consumers, ready;
                ready.reserve(N);
                int live = 0;
                for (int i = 0; i < n_sv; ++i) if (rem_c[i] > 0) ++live;
                for (int u = n_sv; u < N; ++u) {
                    indeg[u] = (dag[u].p1 >= n_sv ? 1 : 0) +
                               ((dag[u].p2 != dag[u].p1 && dag[u].p2 >= n_sv) ? 1 : 0);
                    if (indeg[u] == 0) ready.push_back(u);
                }
                std::vector<int> order;
                order.reserve(M);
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
                        double ap_val = static_cast<double>(
                            anchor_pos[u] == INF_INT ? 1000000 : anchor_pos[u]);

                        double key = 0.0;
                        if (amode == 0) {
                            key = ap_val * 100.0 + static_cast<double>(delta) * 10.0 +
                                  (rem_c[u] == 0 ? -1.0 : 0.0);
                        } else if (amode == 1) {
                            if (peak_u > R) key += 1e8 * static_cast<double>(peak_u - R);
                            if (freed >= 2) {
                                key += -2e7 + static_cast<double>(delta) * 1000.0 + ap_val;
                            } else if (freed == 1 && live >= R - 3) {
                                key += -1e7 + static_cast<double>(delta) * 1000.0 + ap_val;
                            } else {
                                key += ap_val * 100.0 + static_cast<double>(delta) * 10.0;
                            }
                        } else if (amode == 2) {
                            if (peak_u > R) key += 1e8 * static_cast<double>(peak_u - R);
                            double pressure = (live >= R - 5) ? 45.0 : 10.0;
                            double cone_bonus = static_cast<double>(freed) * 14.0 +
                                                (rem_c[u] == 0 ? 8.0 : 0.0);
                            key += ap_val * 4.0 + static_cast<double>(delta) * pressure - cone_bonus;
                        } else {
                            if (peak_u > R) key += 1e8 * static_cast<double>(peak_u - R);
                            key += ap_val * 10.0 + static_cast<double>(delta) * 18.0 -
                                   static_cast<double>(ershov[u]) * 3.0 +
                                   static_cast<double>(rem_c[u]) * 0.5;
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
                    for (int v : consumers[u]) {
                        if (--indeg[v] == 0) ready.push_back(v);
                    }
                }
                return order;
            };
            for (int amode = 0; amode < 4; ++amode) {
                if (try_order(build_anchor_order(amode), true)) return out;
            }
        }
    }

    for (int trial = 0; trial < max_trials; ++trial) {
        double noise = 0.15 + 0.14 * static_cast<double>(trial % 12);
        if (try_order(build_greedy_order(3, rng, noise))) return out;
    }

    // Stage 2.5: Bottleneck Live-Range Squeezing (R < best_peak <= R + 12)
    if (best_peak > R && best_peak <= R + 12 && !best_order.empty()) {
        std::vector<int> cur_ord = best_order;
        std::vector<int> pos_of(N, -1);
        std::vector<int> live_at(M, 0);

        auto eval_ord_squeeze = [&](const std::vector<int>& ord, int& pk_out, int& pk_cnt_out,
                                    int& ex_sum_out, int& t_lo_out, int& t_hi_out) {
            std::vector<int> rc = init_rem_consumers;
            int lv = 0;
            for (int i = 0; i < n_sv; ++i) if (rc[i] > 0) ++lv;
            int pk = lv, pk_c = 0, ex = 0;
            for (int t = 0; t < M; ++t) {
                int u = ord[t], p1 = dag[u].p1, p2 = dag[u].p2, fr = 0;
                if (--rc[p1] == 0) ++fr;
                if (p2 != p1 && --rc[p2] == 0) ++fr;
                int pkt = lv + (fr == 0 ? 1 : 0);
                live_at[t] = pkt;
                if (pkt > pk) { pk = pkt; pk_c = 1; }
                else if (pkt == pk) ++pk_c;
                if (pkt > R) ex += (pkt - R);
                lv = lv - fr + (init_rem_consumers[u] > 0 ? 1 : 0);
            }
            pk_out = pk; pk_cnt_out = pk_c; ex_sum_out = ex;
            t_lo_out = -1; t_hi_out = -1;
            for (int t = 0; t < M; ++t) {
                if (live_at[t] == pk) {
                    t_lo_out = t; t_hi_out = t;
                    while (t_hi_out + 1 < M && live_at[t_hi_out + 1] == pk) ++t_hi_out;
                    break;
                }
            }
        };

        int cur_pk = INF_INT, cur_pkc = INF_INT, cur_ex = INF_INT, t_lo = -1, t_hi = -1;
        eval_ord_squeeze(cur_ord, cur_pk, cur_pkc, cur_ex, t_lo, t_hi);

        for (int sq_iter = 0; sq_iter < 140 && cur_pk > R && t_lo >= 0; ++sq_iter) {
            for (int t = 0; t < M; ++t) pos_of[cur_ord[t]] = t;
            bool moved = false;

            std::vector<std::pair<int, int>> move_a_cands;
            for (int u = n_sv; u < N; ++u) {
                int pu = pos_of[u];
                if (pu < 0 || pu >= t_lo || consumers[u].empty()) continue;
                int last_c = -1, last_ct = -1;
                for (int c : consumers[u]) {
                    if (pos_of[c] > last_ct) { last_ct = pos_of[c]; last_c = c; }
                }
                if (last_ct > t_hi && last_c >= 0) {
                    int p1 = dag[last_c].p1, p2 = dag[last_c].p2;
                    int min_t = 0;
                    if (p1 >= n_sv) min_t = std::max(min_t, pos_of[p1] + 1);
                    if (p2 >= n_sv) min_t = std::max(min_t, pos_of[p2] + 1);
                    if (min_t <= t_lo) move_a_cands.push_back({last_ct, min_t});
                }
            }
            for (size_t ci = 0; ci < std::min<size_t>(move_a_cands.size(), 12); ++ci) {
                int from_t = move_a_cands[ci].first;
                int dest_t = std::max(move_a_cands[ci].second, t_lo);
                if (dest_t >= from_t) continue;
                std::vector<int> trial_ord = cur_ord;
                int val = trial_ord[from_t];
                trial_ord.erase(trial_ord.begin() + from_t);
                trial_ord.insert(trial_ord.begin() + dest_t, val);
                int npk, npkc, nex, nlo, nhi;
                eval_ord_squeeze(trial_ord, npk, npkc, nex, nlo, nhi);
                if (npk < cur_pk || (npk == cur_pk && (npkc < cur_pkc || (npkc == cur_pkc && nex < cur_ex)))) {
                    cur_ord = std::move(trial_ord);
                    cur_pk = npk; cur_pkc = npkc; cur_ex = nex; t_lo = nlo; t_hi = nhi;
                    moved = true;
                    break;
                }
            }
            if (moved) continue;

            std::vector<std::pair<int, int>> move_b_cands;
            for (int t = 0; t < t_lo; ++t) {
                int u = cur_ord[t];
                if (consumers[u].empty()) continue;
                int first_ct = INF_INT;
                for (int c : consumers[u]) first_ct = std::min(first_ct, pos_of[c]);
                if (first_ct > t_hi) move_b_cands.push_back({t, std::min(first_ct - 1, t_hi + 1)});
            }
            for (size_t ci = 0; ci < std::min<size_t>(move_b_cands.size(), 12); ++ci) {
                int from_t = move_b_cands[ci].first;
                int dest_t = move_b_cands[ci].second;
                if (dest_t <= from_t || dest_t >= M) continue;
                std::vector<int> trial_ord = cur_ord;
                int val = trial_ord[from_t];
                trial_ord.erase(trial_ord.begin() + from_t);
                trial_ord.insert(trial_ord.begin() + dest_t, val);
                int npk, npkc, nex, nlo, nhi;
                eval_ord_squeeze(trial_ord, npk, npkc, nex, nlo, nhi);
                if (npk < cur_pk || (npk == cur_pk && (npkc < cur_pkc || (npkc == cur_pkc && nex < cur_ex)))) {
                    cur_ord = std::move(trial_ord);
                    cur_pk = npk; cur_pkc = npkc; cur_ex = nex; t_lo = nlo; t_hi = nhi;
                    moved = true;
                    break;
                }
            }
            if (!moved) break;
        }
        if (cur_pk < best_peak) {
            if (!best_order.empty()) second_best_order = best_order;
            best_peak = cur_pk;
            best_order = cur_ord;
            if (cur_pk <= R && try_order(cur_ord)) return out;
        }
    }

    // Stage 2.6: Bottleneck-Window Local Search (when R < best_peak <= R + 6, hard <= 8 ms cap)
    if (best_peak > R && best_peak <= R + 6 && !best_order.empty()) {
        const auto ls_start = std::chrono::steady_clock::now();
        struct LsEval {
            int peak = INF_INT, peak_cnt = INF_INT, excess_sum = INF_INT;
            int pk_lo = -1, pk_hi = -1, ov_lo = -1, ov_hi = -1;
        };
        auto eval_ls_order = [&](const std::vector<int>& ord, std::vector<int>& lv_buf) -> LsEval {
            LsEval ev;
            lv_buf.assign(M, 0);
            std::vector<int> rc = init_rem_consumers;
            int lv = 0;
            for (int i = 0; i < n_sv; ++i) if (rc[i] > 0) ++lv;
            int pk = lv, pk_c = 0, ex = 0;
            for (int t = 0; t < M; ++t) {
                int u = ord[t], p1 = dag[u].p1, p2 = dag[u].p2, fr = 0;
                if (--rc[p1] == 0) ++fr;
                if (p2 != p1 && --rc[p2] == 0) ++fr;
                int pkt = lv + (fr == 0 ? 1 : 0);
                lv_buf[t] = pkt;
                if (pkt > pk) { pk = pkt; pk_c = 1; }
                else if (pkt == pk) ++pk_c;
                if (pkt > R) {
                    ex += (pkt - R);
                    if (ev.ov_lo < 0) ev.ov_lo = t;
                    ev.ov_hi = t;
                }
                lv = lv - fr + (init_rem_consumers[u] > 0 ? 1 : 0);
            }
            ev.peak = pk; ev.peak_cnt = pk_c; ev.excess_sum = ex;
            for (int t = 0; t < M; ++t) {
                if (lv_buf[t] == pk) {
                    ev.pk_lo = t; ev.pk_hi = t;
                    while (ev.pk_hi + 1 < M && lv_buf[ev.pk_hi + 1] == pk) ++ev.pk_hi;
                    break;
                }
            }
            return ev;
        };
        auto is_better_ls = [](const LsEval& a, const LsEval& b) -> bool {
            if (a.peak != b.peak) return a.peak < b.peak;
            if (a.peak_cnt != b.peak_cnt) return a.peak_cnt < b.peak_cnt;
            return a.excess_sum < b.excess_sum;
        };

        std::vector<std::pair<std::vector<int>, bool>> ls_seeds;
        ls_seeds.push_back({best_order, false});
        if (!anchor_best_order.empty() && anchor_best_order != best_order && anchor_best_peak <= R + 6) {
            ls_seeds.push_back({anchor_best_order, true});
        }

        std::vector<int> pos_of(N, -1), lv_cur, lv_tmp, blk_nodes, trial_ord;
        std::vector<uint8_t> in_blk(N, 0);
        blk_nodes.reserve(8);
        trial_ord.reserve(M);

        for (auto& seed_pair : ls_seeds) {
            std::vector<int> cur_ord = seed_pair.first;
            bool seed_is_anchor = seed_pair.second;
            LsEval cur_ev = eval_ls_order(cur_ord, lv_cur);

            for (int ls_iter = 0; ls_iter < 180 && cur_ev.peak > R && cur_ev.pk_lo >= 0; ++ls_iter) {
                auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - ls_start).count();
                if (elapsed_us >= 8000) break;

                for (int t = 0; t < M; ++t) pos_of[cur_ord[t]] = t;
                LsEval best_cand_ev = cur_ev;
                std::vector<int> best_cand_ord;
                int evals_done = 0;
                const int MAX_EVALS_PER_ITER = 48;

                auto try_pull_block = [&](int target_u, int dest_t) {
                    if (evals_done >= MAX_EVALS_PER_ITER) return;
                    int pu = pos_of[target_u];
                    if (dest_t < 0 || dest_t >= pu) return;
                    blk_nodes.clear();
                    int stk[16], top = 0;
                    stk[top++] = target_u;
                    bool ok = true;
                    while (top > 0) {
                        int x = stk[--top];
                        if (x < n_sv || pos_of[x] < dest_t || in_blk[x]) continue;
                        if (blk_nodes.size() >= 4) { ok = false; break; }
                        in_blk[x] = 1;
                        blk_nodes.push_back(x);
                        int p1 = dag[x].p1, p2 = dag[x].p2;
                        if (p1 >= n_sv && pos_of[p1] >= dest_t && top < 16) stk[top++] = p1;
                        if (p2 != p1 && p2 >= n_sv && pos_of[p2] >= dest_t && top < 16) stk[top++] = p2;
                    }
                    if (ok && !blk_nodes.empty()) {
                        std::sort(blk_nodes.begin(), blk_nodes.end(),
                                  [&](int a, int b) { return pos_of[a] < pos_of[b]; });
                        trial_ord.clear();
                        for (int t = 0; t < dest_t; ++t) trial_ord.push_back(cur_ord[t]);
                        for (int x : blk_nodes) trial_ord.push_back(x);
                        for (int t = dest_t; t < M; ++t) {
                            if (!in_blk[cur_ord[t]]) trial_ord.push_back(cur_ord[t]);
                        }
                        ++evals_done;
                        LsEval tev = eval_ls_order(trial_ord, lv_tmp);
                        if (is_better_ls(tev, best_cand_ev)) {
                            best_cand_ev = tev;
                            best_cand_ord = trial_ord;
                        }
                    }
                    for (int x : blk_nodes) in_blk[x] = 0;
                };

                auto try_delay_block = [&](int source_u, int dest_t) {
                    if (evals_done >= MAX_EVALS_PER_ITER) return;
                    int pu = pos_of[source_u];
                    if (pu < 0 || dest_t <= pu || dest_t >= M) return;
                    blk_nodes.clear();
                    int stk[16], top = 0;
                    stk[top++] = source_u;
                    bool ok = true;
                    while (top > 0) {
                        int x = stk[--top];
                        if (pos_of[x] > dest_t || in_blk[x]) continue;
                        if (blk_nodes.size() >= 4) { ok = false; break; }
                        in_blk[x] = 1;
                        blk_nodes.push_back(x);
                        for (int c : consumers[x]) {
                            if (pos_of[c] <= dest_t && !in_blk[c]) {
                                if (top < 16) stk[top++] = c;
                                else { ok = false; break; }
                            }
                        }
                        if (!ok) break;
                    }
                    if (ok && !blk_nodes.empty()) {
                        std::sort(blk_nodes.begin(), blk_nodes.end(),
                                  [&](int a, int b) { return pos_of[a] < pos_of[b]; });
                        trial_ord.clear();
                        for (int t = 0; t <= dest_t; ++t) {
                            if (!in_blk[cur_ord[t]]) trial_ord.push_back(cur_ord[t]);
                        }
                        for (int x : blk_nodes) trial_ord.push_back(x);
                        for (int t = dest_t + 1; t < M; ++t) trial_ord.push_back(cur_ord[t]);
                        ++evals_done;
                        LsEval tev = eval_ls_order(trial_ord, lv_tmp);
                        if (is_better_ls(tev, best_cand_ev)) {
                            best_cand_ev = tev;
                            best_cand_ord = trial_ord;
                        }
                    }
                    for (int x : blk_nodes) in_blk[x] = 0;
                };

                std::array<std::pair<int, int>, 2> win_list = {{
                    {cur_ev.pk_lo, cur_ev.pk_hi},
                    {cur_ev.ov_lo, cur_ev.ov_hi}
                }};
                int n_win = (cur_ev.ov_lo >= 0 &&
                             (cur_ev.ov_lo != cur_ev.pk_lo || cur_ev.ov_hi != cur_ev.pk_hi)) ? 2 : 1;

                for (int wi = 0; wi < n_win && evals_done < MAX_EVALS_PER_ITER; ++wi) {
                    int w_lo = win_list[wi].first, w_hi = win_list[wi].second;
                    if (w_lo < 0) continue;
                    for (int t = 0; t < w_lo && evals_done < MAX_EVALS_PER_ITER; ++t) {
                        int u = cur_ord[t];
                        if (consumers[u].empty()) continue;
                        int last_c = -1, last_ct = -1, late_cnt = 0;
                        for (int c : consumers[u]) {
                            int pc = pos_of[c];
                            if (pc >= w_lo) ++late_cnt;
                            if (pc > last_ct) { last_ct = pc; last_c = c; }
                        }
                        if (late_cnt == 1 && last_c >= 0 && last_ct >= w_lo) {
                            try_pull_block(last_c, w_lo);
                        }
                    }
                    for (int t = w_lo - 1; t >= 0 && evals_done < MAX_EVALS_PER_ITER; --t) {
                        int u = cur_ord[t];
                        if (consumers[u].empty()) continue;
                        int last_ct = -1;
                        for (int c : consumers[u]) last_ct = std::max(last_ct, pos_of[c]);
                        if (last_ct > w_hi) try_delay_block(u, std::min(M - 1, w_hi));
                    }
                    for (int t = w_lo + 1; t <= w_hi && evals_done < MAX_EVALS_PER_ITER; ++t) {
                        int u = cur_ord[t];
                        int p1 = dag[u].p1, p2 = dag[u].p2;
                        int earliest = 0;
                        if (p1 >= n_sv) earliest = std::max(earliest, pos_of[p1] + 1);
                        if (p2 >= n_sv) earliest = std::max(earliest, pos_of[p2] + 1);
                        if (earliest <= w_lo) try_pull_block(u, w_lo);
                    }
                }
                if (best_cand_ord.empty()) break;
                cur_ord = std::move(best_cand_ord);
                cur_ev = best_cand_ev;
                if (cur_ev.peak <= R) break;
            }
            if (seed_is_anchor && cur_ev.peak < anchor_best_peak) {
                anchor_best_peak = cur_ev.peak;
                anchor_best_order = cur_ord;
            }
            if (cur_ev.peak < best_peak) {
                if (!best_order.empty()) second_best_order = best_order;
                best_peak = cur_ev.peak;
                best_order = cur_ord;
                if (cur_ev.peak <= R && try_order(cur_ord, seed_is_anchor)) return out;
            } else if (cur_ev.peak <= R && try_order(cur_ord, seed_is_anchor)) {
                return out;
            }
            auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - ls_start).count();
            if (elapsed_us >= 8000) break;
        }
    }

    if (diag_out) {
        diag_out->best_peak = best_peak;
        diag_out->best_order = best_order;
        diag_out->second_best_order = second_best_order;
        diag_out->anchor_best_peak = anchor_best_peak;
        diag_out->anchor_best_order = anchor_best_order;
    }

    out.peak_live = best_peak;
    if (!allow_spill) return out;

    // Min-recompute spill fallback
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
            if (u < n_sv || dep > 42 || static_cast<int>(sp.size()) >= MAX_INSTRUCTIONS - 32) {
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

    std::vector<Instr> sp_best = run_spill(best_order);
    if (!pull_order.empty() && pull_order != best_order) {
        auto sp2 = run_spill(pull_order);
        if (!sp2.empty() && (sp_best.empty() || sp2.size() < sp_best.size())) sp_best = std::move(sp2);
    }
    if (!sp_best.empty()) {
        out.valid = true;
        out.program = std::move(sp_best);
        out.topo_order = best_order;
        out.peak_live = best_peak;
        out.used_spill = true;
    }
    return out;
}

// Stage 2.8: Upgraded <= 4-Clone 1-Op Live-Range Splitting (Rematerialization)
static ScheduleResult try_remat_split_to_48(const Puzzle& p,
                                            const std::vector<DagNode>& init_dag,
                                            const std::vector<int>& init_ord,
                                            int max_clones,
                                            u64 rng_seed) {
    ScheduleResult sr;
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;
    const i64 vl = p.value_limit;
    if (max_clones <= 0 || init_dag.size() <= static_cast<size_t>(n_sv) ||
        static_cast<int>(init_ord.size()) != static_cast<int>(init_dag.size()) - n_sv) {
        return sr;
    }

    auto canonicalize_dag_by_order = [&](const std::vector<DagNode>& d, const std::vector<int>& ord)
        -> std::vector<DagNode> {
        const int N = static_cast<int>(d.size());
        std::vector<uint16_t> old_to_new(N, 0);
        std::vector<DagNode> out;
        out.reserve(N);
        for (int i = 0; i < n_sv; ++i) { old_to_new[i] = static_cast<uint16_t>(i); out.push_back(d[i]); }
        for (size_t t = 0; t < ord.size(); ++t) {
            int u = ord[t];
            old_to_new[u] = static_cast<uint16_t>(out.size());
            DagNode dn = d[u];
            dn.p1 = old_to_new[dn.p1];
            dn.p2 = old_to_new[dn.p2];
            out.push_back(dn);
        }
        return out;
    };

    struct TraceInfo {
        int peak = INF_INT, peak_cnt = INF_INT, excess_sum = INF_INT;
        int t_lo = -1, t_hi = -1, ov_lo = -1, ov_hi = -1;
        std::vector<int> live_at, last_use, init_rem_c;
        std::vector<std::vector<int>> uses_of;
    };

    auto compute_trace_chrono = [&](const std::vector<DagNode>& d) -> TraceInfo {
        TraceInfo tr;
        const int N = static_cast<int>(d.size());
        const int M = N - n_sv;
        tr.live_at.assign(M, 0);
        tr.last_use.assign(N, -1);
        tr.uses_of.assign(N, {});
        std::vector<int> rem_c(N, 0);
        for (int t = 0; t < M; ++t) {
            int u = n_sv + t;
            int p1 = d[u].p1, p2 = d[u].p2;
            ++rem_c[p1]; tr.uses_of[p1].push_back(t); tr.last_use[p1] = t;
            if (p2 != p1) { ++rem_c[p2]; tr.uses_of[p2].push_back(t); tr.last_use[p2] = t; }
        }
        tr.init_rem_c = rem_c;
        int live = 0;
        for (int i = 0; i < n_sv; ++i) if (rem_c[i] > 0) ++live;
        int pk = live, pk_cnt = 0, ex_sum = 0;
        for (int t = 0; t < M; ++t) {
            int u = n_sv + t, p1 = d[u].p1, p2 = d[u].p2, freed = 0;
            if (--rem_c[p1] == 0) ++freed;
            if (p2 != p1 && --rem_c[p2] == 0) ++freed;
            int pk_t = live + (freed == 0 ? 1 : 0);
            tr.live_at[t] = pk_t;
            if (pk_t > pk) { pk = pk_t; pk_cnt = 1; }
            else if (pk_t == pk) ++pk_cnt;
            if (pk_t > R) {
                ex_sum += (pk_t - R);
                if (tr.ov_lo < 0) tr.ov_lo = t;
                tr.ov_hi = t;
            }
            live = live - freed + (tr.init_rem_c[u] > 0 ? 1 : 0);
        }
        tr.peak = pk; tr.peak_cnt = pk_cnt; tr.excess_sum = ex_sum;
        for (int t = 0; t < M; ++t) {
            if (tr.live_at[t] == pk) {
                tr.t_lo = t; tr.t_hi = t;
                while (tr.t_hi + 1 < M && tr.live_at[tr.t_hi + 1] == pk) ++tr.t_hi;
                break;
            }
        }
        return tr;
    };

    auto is_better_trace = [](const TraceInfo& a, const TraceInfo& b) -> bool {
        if (a.peak != b.peak) return a.peak < b.peak;
        if (a.peak_cnt != b.peak_cnt) return a.peak_cnt < b.peak_cnt;
        return a.excess_sum < b.excess_sum;
    };

    auto apply_split_dag = [&](const std::vector<DagNode>& d, int w, int split_t, int t_fl,
                               int np1, int np2, uint8_t nop, bool reparent_only) -> std::vector<DagNode> {
        const int N = static_cast<int>(d.size());
        const int M = N - n_sv;
        if (w < n_sv || w >= N || t_fl < 0 || t_fl >= M) return {};
        if (np1 >= n_sv + t_fl || np2 >= n_sv + t_fl) return {};
        if (reparent_only && (np1 == w || np2 == w)) return {};

        std::vector<DagNode> out;
        out.reserve(static_cast<size_t>(N + (reparent_only ? 0 : 1)));
        std::vector<int> old_to_new(N, -1);
        for (int i = 0; i < n_sv; ++i) { old_to_new[i] = i; out.push_back(d[i]); }

        int w_late_new = -1;
        for (int t = 0; t < M; ++t) {
            if (t == t_fl) {
                int r1 = old_to_new[np1], r2 = old_to_new[np2];
                if (r1 < 0 || r2 < 0) return {};
                i64 chk = 0;
                if (!eval_op_safe(nop, static_cast<i64>(out[r1].val),
                                  static_cast<i64>(out[r2].val), vl, chk) ||
                    static_cast<uint64_t>(chk) != d[w].val) return {};
                w_late_new = static_cast<int>(out.size());
                out.push_back(DagNode{d[w].val, static_cast<uint16_t>(r1), static_cast<uint16_t>(r2), nop});
                if (reparent_only) old_to_new[w] = w_late_new;
            }
            int u = n_sv + t;
            if (reparent_only && u == w) continue;
            int op1 = d[u].p1, op2 = d[u].p2;
            int rp1 = (t >= split_t && op1 == w) ? w_late_new : old_to_new[op1];
            int rp2 = (t >= split_t && op2 == w) ? w_late_new : old_to_new[op2];
            if (rp1 < 0 || rp2 < 0) return {};
            old_to_new[u] = static_cast<int>(out.size());
            out.push_back(DagNode{d[u].val, static_cast<uint16_t>(rp1), static_cast<uint16_t>(rp2), d[u].op});
        }
        return out;
    };

    std::vector<DagNode> cur_dag = canonicalize_dag_by_order(init_dag, init_ord);
    int clones_used = 0;

    for (int step = 0; step < max_clones + 2; ++step) {
        TraceInfo cur_tr = compute_trace_chrono(cur_dag);
        if (cur_tr.peak <= R) {
            std::vector<int> chrono_ord(cur_dag.size() - static_cast<size_t>(n_sv));
            std::iota(chrono_ord.begin(), chrono_ord.end(), n_sv);
            std::vector<Instr> prog;
            int pk = emit_order_no_spill(p, cur_dag, chrono_ord, cur_tr.init_rem_c, false, prog);
            if (pk <= R && verify_program_exact(p, prog)) {
                sr.valid = true; sr.program = std::move(prog); sr.topo_order = std::move(chrono_ord);
                sr.peak_live = pk; sr.used_spill = false; sr.remat_clones = clones_used;
                return sr;
            }
            break;
        }
        if (clones_used >= max_clones || cur_tr.t_lo < 0) break;

        const int N = static_cast<int>(cur_dag.size());
        struct SplitCand {
            int score = -INF_INT, w = -1, split_t = -1, t_fl = -1, np1 = -1, np2 = -1;
            uint8_t nop = 0;
            bool reparent_only = false;
        };
        std::vector<SplitCand> scands;
        scands.reserve(64);

        std::vector<std::pair<int, int>> windows;
        windows.push_back({cur_tr.t_lo, cur_tr.t_hi});
        if (cur_tr.ov_lo >= 0 && (cur_tr.ov_lo != cur_tr.t_lo || cur_tr.ov_hi != cur_tr.t_hi)) {
            windows.push_back({cur_tr.ov_lo, cur_tr.ov_hi});
        }

        for (auto [w_lo, w_hi] : windows) {
            std::vector<int> live_hi;
            live_hi.reserve(64);
            for (int u = 0; u < N; ++u) {
                int def_t = (u < n_sv) ? -1 : (u - n_sv);
                if (def_t < w_hi && cur_tr.last_use[u] > w_hi) live_hi.push_back(u);
            }
            std::unordered_map<uint64_t, std::tuple<int, int, uint8_t>> alt_1op;
            alt_1op.reserve(4096);
            auto try_add_alt = [&](int a, int b, uint8_t op) {
                i64 r = 0;
                if (eval_op_safe(op, static_cast<i64>(cur_dag[a].val),
                                 static_cast<i64>(cur_dag[b].val), vl, r)) {
                    uint64_t ur = static_cast<uint64_t>(r);
                    auto it = alt_1op.find(ur);
                    if (it == alt_1op.end()) {
                        alt_1op.emplace(ur, std::make_tuple(a, b, op));
                    } else {
                        int oa = std::get<0>(it->second), ob = std::get<1>(it->second);
                        if (std::min(cur_tr.last_use[a], cur_tr.last_use[b]) >
                            std::min(cur_tr.last_use[oa], cur_tr.last_use[ob])) {
                            it->second = std::make_tuple(a, b, op);
                        }
                    }
                }
            };
            for (size_t i = 0; i < live_hi.size(); ++i) {
                int a = live_hi[i];
                try_add_alt(a, a, OP_ADD); try_add_alt(a, a, OP_MUL); try_add_alt(a, a, OP_DIV);
                for (size_t j = i + 1; j < live_hi.size(); ++j) {
                    int b = live_hi[j];
                    try_add_alt(a, b, OP_ADD); try_add_alt(a, b, OP_MUL);
                    if (cur_dag[a].val > cur_dag[b].val) { try_add_alt(a, b, OP_SUB); try_add_alt(a, b, OP_DIV); }
                    else if (cur_dag[b].val > cur_dag[a].val) { try_add_alt(b, a, OP_SUB); try_add_alt(b, a, OP_DIV); }
                }
            }
            for (int w = n_sv; w < n_sv + w_lo; ++w) {
                const auto& uses = cur_tr.uses_of[w];
                if (uses.empty() || uses.back() <= w_hi) continue;
                bool has_early = false, has_mid = false;
                int t_fl = -1;
                for (int tu : uses) {
                    if (tu < w_lo) has_early = true;
                    else if (tu <= w_hi) has_mid = true;
                    else if (t_fl < 0) t_fl = tu;
                }
                if (t_fl < 0 || has_mid) continue;
                int p1 = cur_dag[w].p1, p2 = cur_dag[w].p2;
                bool p1_live = (cur_tr.last_use[p1] >= t_fl);
                bool p2_live = (cur_tr.last_use[p2] >= t_fl);
                int extra_live = (!p1_live ? 1 : 0) + ((p2 != p1 && !p2_live) ? 1 : 0);

                if (extra_live == 0 && has_early) {
                    int sc = 1000 + (uses.back() - (w - n_sv)) - static_cast<int>(uses.size()) * 5;
                    scands.push_back(SplitCand{sc, w, w_hi + 1, t_fl, p1, p2, cur_dag[w].op, false});
                } else {
                    auto it = alt_1op.find(cur_dag[w].val);
                    if (it != alt_1op.end()) {
                        int a = std::get<0>(it->second), b = std::get<1>(it->second);
                        uint8_t aop = std::get<2>(it->second);
                        if (a != w && b != w && cur_tr.last_use[a] >= t_fl && cur_tr.last_use[b] >= t_fl) {
                            bool reparent = !has_early;
                            int sc = (reparent ? 2500 : 950) + (uses.back() - (w - n_sv));
                            scands.push_back(SplitCand{sc, w, w_hi + 1, t_fl, a, b, aop, reparent});
                        }
                    } else if (extra_live == 1 && has_early && (p1 < n_sv || p2 < n_sv)) {
                        int sc = 300 + (uses.back() - (w - n_sv));
                        scands.push_back(SplitCand{sc, w, w_hi + 1, t_fl, p1, p2, cur_dag[w].op, false});
                    }
                }
            }
        }
        if (scands.empty()) break;
        std::sort(scands.begin(), scands.end(), [](const SplitCand& a, const SplitCand& b) {
            return a.score > b.score;
        });

        TraceInfo best_step_tr = cur_tr;
        std::vector<DagNode> best_step_dag;
        bool best_was_reparent = false;
        const size_t try_lim = std::min<size_t>(scands.size(), 24);
        for (size_t ci = 0; ci < try_lim; ++ci) {
            const auto& sc = scands[ci];
            if (!sc.reparent_only && clones_used >= max_clones) continue;
            auto cand_dag = apply_split_dag(cur_dag, sc.w, sc.split_t, sc.t_fl,
                                            sc.np1, sc.np2, sc.nop, sc.reparent_only);
            if (cand_dag.empty()) continue;
            TraceInfo tr = compute_trace_chrono(cand_dag);
            if (tr.peak <= R) {
                std::vector<int> chrono_ord(cand_dag.size() - static_cast<size_t>(n_sv));
                std::iota(chrono_ord.begin(), chrono_ord.end(), n_sv);
                std::vector<Instr> prog;
                int pk = emit_order_no_spill(p, cand_dag, chrono_ord, tr.init_rem_c, false, prog);
                if (pk <= R && verify_program_exact(p, prog)) {
                    sr.valid = true; sr.program = std::move(prog); sr.topo_order = std::move(chrono_ord);
                    sr.peak_live = pk; sr.used_spill = false;
                    sr.remat_clones = clones_used + (sc.reparent_only ? 0 : 1);
                    return sr;
                }
            }
            if (is_better_trace(tr, best_step_tr)) {
                best_step_tr = tr; best_step_dag = std::move(cand_dag); best_was_reparent = sc.reparent_only;
            }
        }
        if (best_step_dag.empty()) break;
        cur_dag = std::move(best_step_dag);
        if (!best_was_reparent) ++clones_used;
        if (best_step_tr.peak <= R + 2) {
            auto sq = schedule_dag_stage2_core(p, cur_dag, rng_seed ^ static_cast<u64>(clones_used * 97 + 13),
                                               32, false, false, {}, nullptr);
            if (sq.valid && !sq.used_spill && verify_program_exact(p, sq.program)) {
                sq.remat_clones = clones_used;
                return sq;
            }
        }
    }
    return sr;
}

static ScheduleResult schedule_dag_v2(const Puzzle& p, const std::vector<DagNode>& raw_dag,
                                      u64 rng_seed = 42, bool already_pruned = false,
                                      bool preserve_dead_vals = false,
                                      int max_remat_clones = 4,
                                      const std::vector<i64>& anchor_values = {},
                                      int max_trials = 48) {
    std::vector<DagNode> owned;
    const std::vector<DagNode>* dag_ptr = &raw_dag;
    if (!already_pruned) {
        owned = prune_and_dedup_dag(p, raw_dag);
        if (owned.empty()) return {};
        dag_ptr = &owned;
    } else if (raw_dag.empty()) {
        return {};
    }
    const std::vector<DagNode>& dag = *dag_ptr;

    Stage2Diag diag;
    auto r1 = schedule_dag_stage2_core(p, dag, rng_seed, max_trials, false,
                                       preserve_dead_vals, anchor_values, &diag);
    if (r1.valid) {
        if (!preserve_dead_vals) {
            auto opt = post_cse_dce_program(p, r1.program);
            if (opt.size() < r1.program.size() && verify_program_exact(p, opt)) {
                r1.program = std::move(opt);
            }
        }
        return r1;
    }

    // Stage 2.8: Upgraded Rematerialization (seeding best, 2nd-best, AND anchor_best_order!)
    if (!preserve_dead_vals && max_remat_clones > 0 && diag.best_peak > p.registers && !diag.best_order.empty()) {
        int lim = std::min(6, max_remat_clones);
        auto rm = try_remat_split_to_48(p, dag, diag.best_order, lim, rng_seed);
        if (rm.valid) {
            auto opt = post_cse_dce_program(p, rm.program);
            if (opt.size() < rm.program.size() && verify_program_exact(p, opt)) rm.program = std::move(opt);
            return rm;
        }
        if (!diag.second_best_order.empty()) {
            auto rm2 = try_remat_split_to_48(p, dag, diag.second_best_order, lim, rng_seed ^ 0x9999ULL);
            if (rm2.valid) {
                auto opt = post_cse_dce_program(p, rm2.program);
                if (opt.size() < rm2.program.size() && verify_program_exact(p, opt)) rm2.program = std::move(opt);
                return rm2;
            }
        }
        if (!diag.anchor_best_order.empty() &&
            diag.anchor_best_order != diag.best_order &&
            diag.anchor_best_order != diag.second_best_order) {
            auto rm3 = try_remat_split_to_48(p, dag, diag.anchor_best_order, lim, rng_seed ^ 0x5A5A5A5AULL);
            if (rm3.valid) {
                rm3.used_anchor = true;
                auto opt = post_cse_dce_program(p, rm3.program);
                if (opt.size() < rm3.program.size() && verify_program_exact(p, opt)) rm3.program = std::move(opt);
                return rm3;
            }
        }
    }

    // Stage 3: Spill fallback
    return schedule_dag_stage2_core(p, dag, rng_seed, 16, true, preserve_dead_vals, anchor_values, nullptr);
}

// ============================================================================
// 4. DAG Analysis (Exact uint64_t Bitmask + Dynamic Fallback), Pressure
//    Profile, Algebraic Polish & Basin Archive Collector
// ============================================================================

struct DagInfo {
    int n_sv = 0;
    int N = 0;
    bool use_u64 = true;
    int n_words = 1;
    std::vector<i64> targets;
    std::vector<int> tnode;
    std::vector<int> node_to_target;
    std::vector<std::vector<int>> consumers;
    std::vector<u64> reach_u64;           // fast path for NT <= 64
    std::vector<u64> reach_dyn;           // flat [N * n_words] fallback for NT > 64
    std::vector<int> excl_cost;
    std::vector<int> node_aff_count;

    inline int mask_popcount(int u) const {
        return node_aff_count[u];
    }
    inline bool mask_is_subset_of_u64(int u, u64 m) const {
        return reach_u64[u] != 0ULL && (reach_u64[u] & ~m) == 0ULL;
    }
    inline bool mask_has_target(int u, int k) const {
        if (use_u64) return ((reach_u64[u] >> k) & 1ULL) != 0ULL;
        return ((reach_dyn[static_cast<size_t>(u) * n_words + (k >> 6)] >> (k & 63)) & 1ULL) != 0ULL;
    }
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

    const size_t NT = info.targets.size();
    info.use_u64 = (NT <= 64);
    info.n_words = info.use_u64 ? 1 : static_cast<int>((NT + 63) / 64);

    std::unordered_map<i64, int> val_to_node;
    val_to_node.reserve(info.N * 2 + 16);
    for (int i = 0; i < info.N; ++i) {
        i64 v = static_cast<i64>(dag[i].val);
        if (val_to_node.find(v) == val_to_node.end()) val_to_node[v] = i;
    }

    info.tnode.assign(NT, -1);
    for (size_t k = 0; k < NT; ++k) {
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

    info.node_aff_count.assign(info.N, 0);
    info.excl_cost.assign(NT, 0);

    if (info.use_u64) {
        info.reach_u64.assign(info.N, 0ULL);
        for (int u = info.N - 1; u >= 0; --u) {
            u64 m = 0ULL;
            int tk = info.node_to_target[u];
            if (tk >= 0) m |= (1ULL << tk);
            for (int c : info.consumers[u]) m |= info.reach_u64[c];
            info.reach_u64[u] = m;
            info.node_aff_count[u] = popcount64(m);
        }
        for (size_t k = 0; k < NT; ++k) {
            int nd = info.tnode[k];
            if (nd < info.n_sv) continue;
            u64 solo = (1ULL << k);
            if (info.reach_u64[nd] != solo) {
                info.excl_cost[k] = 0;
                continue;
            }
            int cnt = 0;
            for (int u = info.n_sv; u < info.N; ++u) if (info.reach_u64[u] == solo) ++cnt;
            info.excl_cost[k] = cnt;
        }
    } else {
        info.reach_dyn.assign(static_cast<size_t>(info.N) * info.n_words, 0ULL);
        for (int u = info.N - 1; u >= 0; --u) {
            u64* mu = info.reach_dyn.data() + static_cast<size_t>(u) * info.n_words;
            int tk = info.node_to_target[u];
            if (tk >= 0) mu[tk >> 6] |= (1ULL << (tk & 63));
            for (int c : info.consumers[u]) {
                const u64* mc = info.reach_dyn.data() + static_cast<size_t>(c) * info.n_words;
                for (int w = 0; w < info.n_words; ++w) mu[w] |= mc[w];
            }
            int pc = 0;
            for (int w = 0; w < info.n_words; ++w) pc += popcount64(mu[w]);
            info.node_aff_count[u] = pc;
        }
        for (size_t k = 0; k < NT; ++k) {
            int nd = info.tnode[k];
            if (nd < info.n_sv || info.node_aff_count[nd] != 1) continue;
            int cnt = 0;
            for (int u = info.n_sv; u < info.N; ++u) {
                if (info.node_aff_count[u] == 1 && info.mask_has_target(u, static_cast<int>(k))) ++cnt;
            }
            info.excl_cost[k] = cnt;
        }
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
    int steps_at_R = 0;
    int peak_lo = -1;
    int peak_hi = -1;
    std::vector<int> pos_of;
    std::vector<int> last_use;
    std::unordered_map<i64, uint8_t> val_bp;
    std::unordered_map<i64, int> val_to_node;
};

static void compute_prog_pressure(const Puzzle& p, const std::vector<Instr>& prog,
                                  int& peak_out, int& steps_at_R_out) {
    peak_out = 0;
    steps_at_R_out = 0;
    const int R = p.registers;
    const int m = static_cast<int>(prog.size());
    if (R <= 0 || R > 64 || m == 0) return;

    u64 live = 0ULL;
    int pk = 0;
    int at_r = 0;
    for (int k = m - 1; k >= 0; --k) {
        const Instr& ins = prog[static_cast<size_t>(k)];
        u64 after_no_d = live & ~(1ULL << ins.d);
        u64 before_k = after_no_d | (1ULL << ins.i) | (1ULL << ins.j);
        int cnt_before = popcount64(before_k);
        int cnt_after = popcount64(after_no_d | (1ULL << ins.d));
        int cur_live = std::max(cnt_before, cnt_after);
        if (cur_live > pk) pk = cur_live;
        if (cur_live >= R) ++at_r;
        live = before_k;
    }
    peak_out = pk;
    steps_at_R_out = at_r;
}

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
    int at_r = 0;
    std::vector<int> live_at(M, 0);
    for (int t = 0; t < M; ++t) {
        int u = topo_order[t], p1 = dag[u].p1, p2 = dag[u].p2, freed = 0;
        if (--rem_c[p1] == 0) ++freed;
        if (p2 != p1 && --rem_c[p2] == 0) ++freed;
        int pk_t = live + (freed == 0 ? 1 : 0);
        live_at[t] = pk_t;
        pk = std::max(pk, pk_t);
        if (pk_t >= p.registers) ++at_r;
        live = live - freed + (fanout[u] > 0 ? 1 : 0);
    }

    prof.peak_live = pk;
    prof.steps_at_R = at_r;
    prof.pos_of = pos_of;
    prof.last_use = last_use;
    prof.val_bp.reserve(static_cast<size_t>(N) * 2 + 16);
    prof.val_to_node.reserve(static_cast<size_t>(N) * 2 + 16);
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
    const int pk_thresh = std::max(std::max(1, p.registers - 2), pk - 1);
    for (int t = 0; t < M; ++t) {
        if (live_at[t] >= pk_thresh) {
            if (prof.peak_lo < 0) prof.peak_lo = t;
            prof.peak_hi = t;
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
        i64 dv = static_cast<i64>(dag[u].val);
        prof.val_bp[dv] = bp;
        if (prof.val_to_node.find(dv) == prof.val_to_node.end()) prof.val_to_node[dv] = u;
    }
    prof.valid = true;
    return prof;
}

// Fast 384-node bitset (6 x uint64_t) with overflow vector fallback for N > 384
struct NodeBitset384 {
    std::array<uint64_t, 6> w{};
    std::vector<uint8_t> overflow;

    inline void reset() {
        w.fill(0ULL);
        overflow.clear();
    }
    inline void set(int idx) {
        if (idx < 0) return;
        if (idx < 384) {
            w[static_cast<size_t>(idx >> 6)] |= (1ULL << (idx & 63));
        } else {
            size_t o = static_cast<size_t>(idx - 384);
            if (o >= overflow.size()) overflow.resize(o + 1, 0);
            overflow[o] = 1;
        }
    }
    inline bool test(int idx) const {
        if (idx < 0) return true;
        if (idx < 384) return ((w[static_cast<size_t>(idx >> 6)] >> (idx & 63)) & 1ULL) != 0ULL;
        size_t o = static_cast<size_t>(idx - 384);
        return (o < overflow.size()) && (overflow[o] != 0);
    }
};

struct PostDomCone {
    int u = -1;
    int dom_gain = 0;
    int deps = 0;
    int u_bitlen = 0;
    std::vector<uint8_t> in_fwd;
    std::vector<uint8_t> ext_reach;
    std::vector<int> v_safe_ids;
    std::unordered_set<i64> v_safe_vals;
    NodeBitset384 forbidden_mask;  // bits set for desc(u) | dom_cone(u) | {u}
};

static PostDomCone compute_post_dom_cone(const std::vector<DagNode>& dag, const DagInfo& info, int u) {
    PostDomCone cone;
    const int N = info.N;
    const int n_sv = info.n_sv;
    if (u < n_sv || u >= N) return cone;

    cone.u = u;
    cone.deps = info.node_aff_count[u];
    cone.u_bitlen = bitlen64(static_cast<i64>(dag[u].val));
    cone.in_fwd.assign(N, 0);
    cone.ext_reach.assign(N, 0);

    std::vector<int> q;
    q.reserve(N);
    for (int c : info.consumers[u]) {
        if (!cone.in_fwd[c]) { cone.in_fwd[c] = 1; q.push_back(c); }
    }
    for (size_t head = 0; head < q.size(); ++head) {
        int cur = q[head];
        for (int c : info.consumers[cur]) {
            if (!cone.in_fwd[c]) { cone.in_fwd[c] = 1; q.push_back(c); }
        }
    }

    q.clear();
    for (int i = 0; i < n_sv; ++i) cone.ext_reach[i] = 1;
    for (int tn : info.tnode) {
        if (tn >= 0 && tn < N && !cone.ext_reach[tn]) {
            cone.ext_reach[tn] = 1;
            q.push_back(tn);
        }
    }
    for (size_t head = 0; head < q.size(); ++head) {
        int w = q[head];
        if (w == u || w < n_sv) continue;
        int p1 = dag[w].p1, p2 = dag[w].p2;
        if (!cone.ext_reach[p1]) { cone.ext_reach[p1] = 1; q.push_back(p1); }
        if (!cone.ext_reach[p2]) { cone.ext_reach[p2] = 1; q.push_back(p2); }
    }

    int priv_cnt = 0;
    for (int w = n_sv; w < N; ++w) {
        if (w != u && !cone.ext_reach[w]) ++priv_cnt;
    }
    cone.dom_gain = cone.ext_reach[u] ? (1 + priv_cnt) : 0;

    cone.v_safe_ids.reserve(N);
    cone.v_safe_vals.reserve(static_cast<size_t>(N) * 2 + 16);
    for (int w = 0; w < N; ++w) {
        if (cone.ext_reach[w] && w != u && !cone.in_fwd[w]) {
            cone.v_safe_ids.push_back(w);
            cone.v_safe_vals.insert(static_cast<i64>(dag[w].val));
        } else {
            cone.forbidden_mask.set(w);
        }
    }
    return cone;
}

static std::vector<DagNode> fast_algebraic_dag_polish(const Puzzle& p, const std::vector<DagNode>& dag) {
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int N = static_cast<int>(dag.size());
    if (N <= n_sv + 2) return dag;

    std::vector<DagNode> cur = dag;
    std::unordered_map<uint64_t, uint16_t> val_idx;
    val_idx.reserve(N * 2 + 16);
    for (int i = 0; i < N; ++i) {
        if (val_idx.find(cur[i].val) == val_idx.end()) val_idx[cur[i].val] = static_cast<uint16_t>(i);
    }

    bool changed = false;
    for (int u = n_sv; u < N; ++u) {
        uint8_t op = cur[u].op;
        int a = cur[u].p1, b = cur[u].p2;
        // Distributive: a*c +- b*c -> (a+-b)*c when (a+-b) exists earlier
        if ((op == OP_ADD || op == OP_SUB) && a >= n_sv && b >= n_sv &&
            cur[a].op == OP_MUL && cur[b].op == OP_MUL) {
            int ap[2] = {cur[a].p1, cur[a].p2};
            int bp[2] = {cur[b].p1, cur[b].p2};
            bool hit = false;
            for (int ia = 0; ia < 2 && !hit; ++ia) {
                for (int ib = 0; ib < 2 && !hit; ++ib) {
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
                                    hit = true;
                                }
                            }
                        }
                    }
                }
            }
            if (hit) continue;
        }
        // Re-association shortcut: (x + y) + z -> x + (y + z) if (y + z) exists earlier
        if (op == OP_ADD && a >= n_sv && cur[a].op == OP_ADD) {
            int x = cur[a].p1, y = cur[a].p2, z = b;
            i64 yz = 0;
            if (eval_op_safe(OP_ADD, static_cast<i64>(cur[y].val),
                             static_cast<i64>(cur[z].val), p.value_limit, yz)) {
                auto it = val_idx.find(static_cast<uint64_t>(yz));
                if (it != val_idx.end() && it->second < u && x < u) {
                    cur[u].p1 = static_cast<uint16_t>(x);
                    cur[u].p2 = it->second;
                    changed = true;
                }
            }
        }
    }
    if (!changed) return dag;
    auto pr = prune_and_dedup_dag(p, cur);
    return (!pr.empty() && pr.size() < dag.size()) ? pr : dag;
}

// Basin Archive Collector (compatible with src/recombine_cpsat.py --extra-basins)
struct ArchivedBasin {
    std::string tag;
    int ops = 0;
    int half_step = 0;
    int ft_step = 0;
    int peak_live = 48;
    int steps_at_R = 0;
    std::vector<Instr> program;
    std::vector<uint64_t> non_target_vals;
};

static void compute_prog_step_metrics(const Puzzle& p, const std::vector<Instr>& prog,
                                      int& ft_step_out, int& half_step_out) {
    ft_step_out = 0;
    half_step_out = 0;
    const int R = p.registers;
    if (R <= 0 || R > 64 || static_cast<int>(p.starting_values.size()) > R) return;
    std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());
    std::unordered_set<i64> rem;
    for (i64 t : p.targets) if (!sv_set.count(t)) rem.insert(t);
    const int NT = static_cast<int>(rem.size());
    if (NT == 0) return;
    const int half_need = (NT + 1) / 2;
    std::array<i64, 64> regs{};
    std::array<bool, 64> def{};
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        regs[i] = p.starting_values[i];
        def[i] = true;
    }
    int hits = 0;
    ft_step_out = static_cast<int>(prog.size());
    half_step_out = static_cast<int>(prog.size());
    for (size_t k = 0; k < prog.size(); ++k) {
        const Instr& ins = prog[k];
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R || !def[ins.i] || !def[ins.j]) return;
        i64 res = 0;
        if (!eval_op_safe(ins.op, regs[ins.i], regs[ins.j], p.value_limit, res)) return;
        regs[ins.d] = res;
        def[ins.d] = true;
        auto it = rem.find(res);
        if (it != rem.end()) {
            rem.erase(it);
            ++hits;
            if (hits == 1) ft_step_out = static_cast<int>(k);
            if (hits == half_need) half_step_out = static_cast<int>(k);
        }
    }
}

static std::vector<uint64_t> extract_sorted_non_target_vals(const Puzzle& p,
                                                            const std::vector<Instr>& prog) {
    std::unordered_set<i64> skip(p.starting_values.begin(), p.starting_values.end());
    for (i64 t : p.targets) skip.insert(t);
    std::array<i64, 64> regs{};
    std::array<bool, 64> def{};
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        regs[i] = p.starting_values[i];
        def[i] = true;
    }
    std::vector<uint64_t> out;
    out.reserve(prog.size());
    for (const Instr& ins : prog) {
        i64 res = 0;
        if (!eval_op_safe(ins.op, regs[ins.i], regs[ins.j], p.value_limit, res)) break;
        regs[ins.d] = res;
        def[ins.d] = true;
        if (!skip.count(res)) out.push_back(static_cast<uint64_t>(res));
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

static double jaccard_diff_sorted(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    if (a.empty() && b.empty()) return 0.0;
    size_t i = 0, j = 0, inter = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { ++inter; ++i; ++j; }
        else if (a[i] < b[j]) ++i;
        else ++j;
    }
    size_t uni = a.size() + b.size() - inter;
    return (uni == 0) ? 0.0 : (1.0 - static_cast<double>(inter) / static_cast<double>(uni));
}

static size_t count_diff_in_a_not_b_sorted(const std::vector<uint64_t>& a,
                                           const std::vector<uint64_t>& b) {
    size_t i = 0, j = 0, diff = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { ++i; ++j; }
        else if (a[i] < b[j]) { ++diff; ++i; }
        else { ++j; }
    }
    diff += (a.size() - i);
    return diff;
}

struct BasinArchiveCollector {
    static constexpr size_t MAX_RAW_POOL = 48;
    static constexpr size_t TOP_K = 6;
    static constexpr int TIER1_OPS_SLACK = 2;
    static constexpr int TIER1_LOWPK_SLACK = 6;
    static constexpr double MIN_JACCARD_DIFF = 0.05;
    std::vector<ArchivedBasin> pool;

    void submit_program(const Puzzle& p, const std::vector<Instr>& prog,
                        const std::string& tag, int ref_best_len, int peak_live = 48,
                        int steps_at_R = 0) {
        const int ops = static_cast<int>(prog.size());
        if (ops > ref_best_len + TIER1_LOWPK_SLACK) return;
        if (!verify_program_exact(p, prog)) return;
        int ft_s = 0, half_s = 0;
        compute_prog_step_metrics(p, prog, ft_s, half_s);
        auto nt_vals = extract_sorted_non_target_vals(p, prog);
        const bool is_core_tag = (tag == "core_1exit" || tag == "bal_r2r2");
        const size_t min_nd = is_core_tag ? 3ULL : 4ULL;
        for (auto& ex : pool) {
            double jd = jaccard_diff_sorted(nt_vals, ex.non_target_vals);
            size_t nd = count_diff_in_a_not_b_sorted(nt_vals, ex.non_target_vals);
            if (jd < 0.03 && nd < min_nd) {
                if (ops < ex.ops || (ops == ex.ops && (peak_live < ex.peak_live ||
                                                       (peak_live == ex.peak_live && steps_at_R < ex.steps_at_R)))) {
                    ex.tag = tag;
                    ex.ops = ops;
                    ex.half_step = half_s;
                    ex.ft_step = ft_s;
                    ex.peak_live = peak_live;
                    ex.steps_at_R = steps_at_R;
                    ex.program = prog;
                    ex.non_target_vals = std::move(nt_vals);
                }
                return;
            }
        }
        pool.push_back(ArchivedBasin{tag, ops, half_s, ft_s, peak_live, steps_at_R, prog, std::move(nt_vals)});
        if (pool.size() > MAX_RAW_POOL) {
            std::sort(pool.begin(), pool.end(), [](const ArchivedBasin& a, const ArchivedBasin& b) {
                if (a.ops != b.ops) return a.ops < b.ops;
                if (a.peak_live != b.peak_live) return a.peak_live < b.peak_live;
                if (a.steps_at_R != b.steps_at_R) return a.steps_at_R < b.steps_at_R;
                return a.half_step < b.half_step;
            });
            pool.resize(MAX_RAW_POOL);
        }
    }

    std::vector<ArchivedBasin> finalize(const Puzzle& p, const std::vector<Instr>& p_best) const {
        std::vector<ArchivedBasin> selected;
        if (pool.empty()) return selected;
        const int best_len = static_cast<int>(p_best.size());
        const auto v_best = extract_sorted_non_target_vals(p, p_best);

        std::vector<const ArchivedBasin*> eligible;
        eligible.reserve(pool.size());
        for (const auto& b : pool) {
            if (!verify_program_exact(p, b.program)) continue;
            double jdiff = jaccard_diff_sorted(b.non_target_vals, v_best);
            size_t ndiff = count_diff_in_a_not_b_sorted(b.non_target_vals, v_best);
            const bool cluster_diverse =
                (b.ops <= best_len + 1) && (ndiff >= 4) &&
                (b.tag == "cluster_fan2" || b.tag == "hub_inject");
            const bool core_diverse =
                (b.ops <= best_len + 1) && (ndiff >= 3) &&
                (b.tag == "core_1exit" || b.tag == "bal_r2r2");
            if (!cluster_diverse && !core_diverse && jdiff < MIN_JACCARD_DIFF) continue;
            if (cluster_diverse || core_diverse || b.ops <= best_len + TIER1_OPS_SLACK ||
                (b.ops <= best_len + TIER1_LOWPK_SLACK && (b.peak_live <= p.registers - 2 || jdiff >= 0.15))) {
                eligible.push_back(&b);
            }
        }
        std::sort(eligible.begin(), eligible.end(), [](const ArchivedBasin* a, const ArchivedBasin* b) {
            if (a->ops != b->ops) return a->ops < b->ops;
            if (a->peak_live != b->peak_live) return a->peak_live < b->peak_live;
            if (a->steps_at_R != b->steps_at_R) return a->steps_at_R < b->steps_at_R;
            if (a->half_step != b->half_step) return a->half_step < b->half_step;
            return a->tag < b->tag;
        });

        auto is_distinct = [&](const ArchivedBasin* cand) -> bool {
            const bool cand_core = (cand->tag == "core_1exit" || cand->tag == "bal_r2r2");
            for (const auto& s : selected) {
                double jd = jaccard_diff_sorted(cand->non_target_vals, s.non_target_vals);
                size_t nd = count_diff_in_a_not_b_sorted(cand->non_target_vals, s.non_target_vals);
                size_t thresh_nd = (cand_core || s.tag == "core_1exit" || s.tag == "bal_r2r2") ? 3ULL : 4ULL;
                if (jd < MIN_JACCARD_DIFF && nd < thresh_nd) {
                    return false;
                }
            }
            return true;
        };

        static const char* TAG_ORDER[7] = {
            "core_1exit", "bal_r2r2", "cluster_fan2", "hub_inject", "r4_hit", "leaf_r3", "anchor_or_remat"
        };
        for (const char* want_tag : TAG_ORDER) {
            if (selected.size() >= TOP_K) break;
            for (const ArchivedBasin* cand : eligible) {
                if (cand->tag == want_tag && is_distinct(cand)) {
                    selected.push_back(*cand);
                    break;
                }
            }
        }
        for (const ArchivedBasin* cand : eligible) {
            if (selected.size() >= TOP_K) break;
            if (is_distinct(cand)) selected.push_back(*cand);
        }
        return selected;
    }
};

// ============================================================================
// 5. GB-Scale Shared-Memory Parallel Table Infrastructure
//    - 512 order-preserving buckets
//    - 12-byte SoA for R_2 / R_3 (uint64_t val + uint32_t recipe)
//    - 13-byte SoA for R_4 (uint64_t val + uint32_t r3_idx + uint8_t packed_op_v)
//    - Bounded-RAM 4-pass 16-bit LSD radix sort + in-place MSD American Flag Sort
// ============================================================================

static constexpr size_t NUM_BUCKETS = 512;

static inline uint32_t val_bucket_512(uint64_t v) {
    if (v < 8ULL) return static_cast<uint32_t>(v);
    int bl = 64 - __builtin_clzll(v);
    uint32_t sub = static_cast<uint32_t>((v >> (bl - 4)) & 7ULL);
    uint32_t b = static_cast<uint32_t>((bl - 4) * 8 + 8) + sub;
    return (b < NUM_BUCKETS) ? b : static_cast<uint32_t>(NUM_BUCKETS - 1);
}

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

// --- 12-byte SoA sorting (vals + recs) ---
static inline void insertion_sort_soa12(uint64_t* vals, uint32_t* recs, size_t n) {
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

static void radix_sort_16bit_soa12(uint64_t* vals, uint32_t* recs, size_t n,
                                   std::vector<uint64_t>& tmp_v,
                                   std::vector<uint32_t>& tmp_r,
                                   std::vector<uint32_t>& hist) {
    if (n <= 1) return;
    if (n <= 48) { insertion_sort_soa12(vals, recs, n); return; }
    uint64_t v0 = vals[0], diff = 0;
    for (size_t i = 1; i < n; ++i) diff |= (vals[i] ^ v0);
    if (diff == 0) return;

    if (tmp_v.size() < n) tmp_v.resize(n);
    if (tmp_r.size() < n) tmp_r.resize(n);
    if (hist.size() < 65536) hist.resize(65536);

    uint64_t* src_v = vals; uint32_t* src_r = recs;
    uint64_t* dst_v = tmp_v.data(); uint32_t* dst_r = tmp_r.data();

    for (int pass = 0; pass < 4; ++pass) {
        int shift = pass * 16;
        if (((diff >> shift) & 0xFFFFULL) == 0ULL) continue;
        std::memset(hist.data(), 0, 65536 * sizeof(uint32_t));
        for (size_t i = 0; i < n; ++i) ++hist[(src_v[i] >> shift) & 0xFFFFULL];
        uint32_t sum = 0;
        for (size_t b = 0; b < 65536; ++b) { uint32_t c = hist[b]; hist[b] = sum; sum += c; }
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

static void sort_bucket_bounded_ram12(uint64_t* vals, uint32_t* recs, size_t n, size_t lsd_max,
                                      std::vector<uint64_t>& tmp_v,
                                      std::vector<uint32_t>& tmp_r,
                                      std::vector<uint32_t>& hist) {
    if (n <= lsd_max) {
        radix_sort_16bit_soa12(vals, recs, n, tmp_v, tmp_r, hist);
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
    for (size_t b = 0; b < 256; ++b) { start[b] = acc; next_pos[b] = acc; acc += cnt[b]; end_pos[b] = acc; }
    for (size_t b = 0; b < 256; ++b) {
        while (next_pos[b] < end_pos[b]) {
            size_t idx = next_pos[b];
            size_t dst_b = static_cast<size_t>((vals[idx] >> shift) & 0xFFULL);
            if (dst_b == b) ++next_pos[b];
            else {
                size_t swap_idx = next_pos[dst_b]++;
                std::swap(vals[idx], vals[swap_idx]);
                std::swap(recs[idx], recs[swap_idx]);
            }
        }
    }
    for (size_t b = 0; b < 256; ++b) {
        if (cnt[b] > 1) {
            sort_bucket_bounded_ram12(vals + start[b], recs + start[b], cnt[b], lsd_max, tmp_v, tmp_r, hist);
        }
    }
}

// --- 13-byte SoA sorting (vals + r3idx + opv) ---
static inline void insertion_sort_soa13(uint64_t* vals, uint32_t* r3i, uint8_t* opv, size_t n) {
    for (size_t i = 1; i < n; ++i) {
        uint64_t kv = vals[i];
        uint32_t kr = r3i[i];
        uint8_t kb = opv[i];
        size_t j = i;
        while (j > 0 && vals[j - 1] > kv) {
            vals[j] = vals[j - 1];
            r3i[j] = r3i[j - 1];
            opv[j] = opv[j - 1];
            --j;
        }
        vals[j] = kv;
        r3i[j] = kr;
        opv[j] = kb;
    }
}

static void radix_sort_16bit_soa13(uint64_t* vals, uint32_t* r3i, uint8_t* opv, size_t n,
                                   std::vector<uint64_t>& tmp_v,
                                   std::vector<uint32_t>& tmp_r,
                                   std::vector<uint8_t>& tmp_b,
                                   std::vector<uint32_t>& hist) {
    if (n <= 1) return;
    if (n <= 48) { insertion_sort_soa13(vals, r3i, opv, n); return; }
    uint64_t v0 = vals[0], diff = 0;
    for (size_t i = 1; i < n; ++i) diff |= (vals[i] ^ v0);
    if (diff == 0) return;

    if (tmp_v.size() < n) tmp_v.resize(n);
    if (tmp_r.size() < n) tmp_r.resize(n);
    if (tmp_b.size() < n) tmp_b.resize(n);
    if (hist.size() < 65536) hist.resize(65536);

    uint64_t* src_v = vals; uint32_t* src_r = r3i; uint8_t* src_b = opv;
    uint64_t* dst_v = tmp_v.data(); uint32_t* dst_r = tmp_r.data(); uint8_t* dst_b = tmp_b.data();

    for (int pass = 0; pass < 4; ++pass) {
        int shift = pass * 16;
        if (((diff >> shift) & 0xFFFFULL) == 0ULL) continue;
        std::memset(hist.data(), 0, 65536 * sizeof(uint32_t));
        for (size_t i = 0; i < n; ++i) ++hist[(src_v[i] >> shift) & 0xFFFFULL];
        uint32_t sum = 0;
        for (size_t b = 0; b < 65536; ++b) { uint32_t c = hist[b]; hist[b] = sum; sum += c; }
        for (size_t i = 0; i < n; ++i) {
            uint32_t pos = hist[(src_v[i] >> shift) & 0xFFFFULL]++;
            dst_v[pos] = src_v[i];
            dst_r[pos] = src_r[i];
            dst_b[pos] = src_b[i];
        }
        std::swap(src_v, dst_v);
        std::swap(src_r, dst_r);
        std::swap(src_b, dst_b);
    }
    if (src_v != vals) {
        std::memcpy(vals, src_v, n * sizeof(uint64_t));
        std::memcpy(r3i, src_r, n * sizeof(uint32_t));
        std::memcpy(opv, src_b, n * sizeof(uint8_t));
    }
}

static void sort_bucket_bounded_ram13(uint64_t* vals, uint32_t* r3i, uint8_t* opv, size_t n,
                                      size_t lsd_max,
                                      std::vector<uint64_t>& tmp_v,
                                      std::vector<uint32_t>& tmp_r,
                                      std::vector<uint8_t>& tmp_b,
                                      std::vector<uint32_t>& hist) {
    if (n <= lsd_max) {
        radix_sort_16bit_soa13(vals, r3i, opv, n, tmp_v, tmp_r, tmp_b, hist);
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
    for (size_t b = 0; b < 256; ++b) { start[b] = acc; next_pos[b] = acc; acc += cnt[b]; end_pos[b] = acc; }
    for (size_t b = 0; b < 256; ++b) {
        while (next_pos[b] < end_pos[b]) {
            size_t idx = next_pos[b];
            size_t dst_b = static_cast<size_t>((vals[idx] >> shift) & 0xFFULL);
            if (dst_b == b) ++next_pos[b];
            else {
                size_t swap_idx = next_pos[dst_b]++;
                std::swap(vals[idx], vals[swap_idx]);
                std::swap(r3i[idx], r3i[swap_idx]);
                std::swap(opv[idx], opv[swap_idx]);
            }
        }
    }
    for (size_t b = 0; b < 256; ++b) {
        if (cnt[b] > 1) {
            sort_bucket_bounded_ram13(vals + start[b], r3i + start[b], opv + start[b], cnt[b],
                                      lsd_max, tmp_v, tmp_r, tmp_b, hist);
        }
    }
}

struct SharedGbWorkspace {
    static constexpr int MAX_THREADS = 16;

    SafeMemPlan plan;

    // Primary 12-byte SoA table: Engine 1 R_2 OR Engine 2 R_3 (up to 64M -> 768 MB)
    std::vector<uint64_t> vals;
    std::vector<uint32_t> recipes;
    size_t table_size = 0;

    // Secondary 13-byte SoA table: Engine 2 R_4 OR Engine 1 stratified E1_R3 (up to 220M -> 2.86 GB)
    std::vector<uint64_t> r4_vals;
    std::vector<uint32_t> r4_r3idx;
    std::vector<uint8_t> r4_opv;
    size_t r4_size = 0;

    // Reusable auxiliary Bloom + Maps (~37 MB total)
    BlockedBloom bloom_e1;     // 256 KB
    FlatU64Map map_e1;         // 4 MB (262,144 slots)
    BlockedBloom bloom_e2_vr1; // 64 KB
    FlatU64Map map_e2_vr1;     // 256 KB (16,384 slots)
    BlockedBloom bloom_e2_r2;  // 256 KB
    FlatU64Map map_e2_r2;      // 32 MB (2,097,152 slots, <0.5 load factor for <= 900K R2)

    struct ThreadScratch {
        std::vector<uint64_t> tmp_v;
        std::vector<uint32_t> tmp_r;
        std::vector<uint8_t> tmp_b;
        std::vector<uint32_t> hist;
    };
    std::array<ThreadScratch, MAX_THREADS> tscratch;

    size_t peak_table_bytes = 0;

    void init(const SafeMemPlan& p_in) {
        plan = p_in;
        bloom_e1.init_words(32768);
        map_e1.init(262144);
        bloom_e2_vr1.init_words(8192);
        map_e2_vr1.init(16384);
        bloom_e2_r2.init_words(32768);
        map_e2_r2.init(2097152);
    }

    // Strict pre-allocation RAM check before resizing primary 12B table
    size_t safe_resize_primary(size_t want_n) {
        // Primary table alone (when r4 is cleared) or with r4
        const size_t max_by_budget = plan.table_budget_bytes / 12ULL;
        size_t n = std::min(want_n, max_by_budget);
        if (n > vals.capacity()) {
            // Clear r4 first if reallocating primary would momentarily exceed budget
            if (static_cast<u128>(n) * 12ULL + static_cast<u128>(r4_vals.capacity()) * 13ULL >
                static_cast<u128>(plan.table_budget_bytes)) {
                r4_vals.clear(); r4_vals.shrink_to_fit();
                r4_r3idx.clear(); r4_r3idx.shrink_to_fit();
                r4_opv.clear(); r4_opv.shrink_to_fit();
                r4_size = 0;
            }
            vals.clear(); vals.shrink_to_fit();
            recipes.clear(); recipes.shrink_to_fit();
        }
        vals.resize(n);
        recipes.resize(n);
        size_t cur_bytes = vals.capacity() * 12ULL + r4_vals.capacity() * 13ULL;
        if (cur_bytes > peak_table_bytes) peak_table_bytes = cur_bytes;
        return n;
    }

    // Strict pre-allocation RAM check before resizing 13B R_4 table (while keeping primary table alive!)
    size_t safe_resize_r4(size_t want_n) {
        const size_t primary_bytes = vals.capacity() * 12ULL;
        if (primary_bytes + 4096ULL * 13ULL >= plan.table_budget_bytes) {
            r4_size = 0;
            return 0;
        }
        const size_t rem_bytes = plan.table_budget_bytes - primary_bytes;
        const size_t max_n = rem_bytes / 13ULL;
        size_t n = std::min(want_n, max_n);
        if (n > r4_vals.capacity()) {
            r4_vals.clear(); r4_vals.shrink_to_fit();
            r4_r3idx.clear(); r4_r3idx.shrink_to_fit();
            r4_opv.clear(); r4_opv.shrink_to_fit();
        }
        r4_vals.resize(n);
        r4_r3idx.resize(n);
        r4_opv.resize(n);
        size_t cur_bytes = vals.capacity() * 12ULL + r4_vals.capacity() * 13ULL;
        if (cur_bytes > peak_table_bytes) peak_table_bytes = cur_bytes;
        return n;
    }

    inline bool binary_search_primary(uint64_t target, uint32_t& rec_out) const {
        if (table_size == 0) return false;
        const uint64_t* base = vals.data();
        const uint64_t* it = std::lower_bound(base, base + table_size, target);
        if (it != base + table_size && *it == target) {
            rec_out = recipes[static_cast<size_t>(it - base)];
            return true;
        }
        return false;
    }

    inline bool binary_search_r4(uint64_t target, size_t& idx_out) const {
        if (r4_size == 0) return false;
        const uint64_t* base = r4_vals.data();
        const uint64_t* it = std::lower_bound(base, base + r4_size, target);
        if (it != base + r4_size && *it == target) {
            idx_out = static_cast<size_t>(it - base);
            return true;
        }
        return false;
    }
};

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
    bool used_r4 = false;
    bool used_bal_r2r2 = false;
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

static std::vector<DagNode> splice_single_dom_collapse(
    const Puzzle& p, const std::vector<DagNode>& dag,
    const PostDomCone& cone, const std::vector<RepairStep>& new_steps) {

    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int u = cone.u;
    if (u < n_sv || u >= N) return {};
    const i64 u_val = static_cast<i64>(dag[u].val);

    std::vector<DagNode> cand;
    cand.reserve(static_cast<size_t>(N) + new_steps.size() + 4);
    std::vector<int> old_to_new(N, -1);
    std::unordered_map<uint64_t, uint16_t> val_id;
    val_id.reserve(static_cast<size_t>(N) * 2 + 16);

    for (int w : cone.v_safe_ids) {
        uint16_t nid = static_cast<uint16_t>(cand.size());
        DagNode dn = dag[w];
        if (w >= n_sv) {
            int np1 = old_to_new[dn.p1], np2 = old_to_new[dn.p2];
            if (np1 < 0 || np2 < 0) return {};
            dn.p1 = static_cast<uint16_t>(np1);
            dn.p2 = static_cast<uint16_t>(np2);
        }
        cand.push_back(dn);
        old_to_new[w] = nid;
        if (!val_id.count(dn.val)) val_id[dn.val] = nid;
    }

    for (const auto& st : new_steps) {
        if (val_id.count(static_cast<uint64_t>(st.val))) continue;
        auto it1 = val_id.find(static_cast<uint64_t>(st.a));
        auto it2 = val_id.find(static_cast<uint64_t>(st.b));
        if (it1 == val_id.end() || it2 == val_id.end()) return {};
        i64 chk = 0;
        if (!eval_op_safe(st.op, st.a, st.b, p.value_limit, chk) || chk != st.val) return {};
        uint16_t nid = static_cast<uint16_t>(cand.size());
        cand.push_back(DagNode{static_cast<uint64_t>(st.val), it1->second, it2->second, st.op});
        val_id[static_cast<uint64_t>(st.val)] = nid;
    }
    auto it_u = val_id.find(static_cast<uint64_t>(u_val));
    if (it_u == val_id.end()) return {};
    old_to_new[u] = it_u->second;

    for (int w = n_sv; w < N; ++w) {
        if (!cone.in_fwd[w] || !cone.ext_reach[w] || w == u) continue;
        int np1 = old_to_new[dag[w].p1], np2 = old_to_new[dag[w].p2];
        if (np1 < 0 || np2 < 0) return {};
        uint16_t nid = static_cast<uint16_t>(cand.size());
        cand.push_back(DagNode{dag[w].val, static_cast<uint16_t>(np1), static_cast<uint16_t>(np2), dag[w].op});
        old_to_new[w] = nid;
    }

    return prune_and_dedup_dag(p, cand);
}

// ============================================================================
// 7. Engine 1 — Low-Pressure Value-DAG R_2 & Stratified E1_R3
//    Targeting <= 5-op (40b), <= 6-op (50b), and <= 7-op (60b) hits!
// ============================================================================

struct Engine1Context {
    static constexpr size_t MAX_VLP = 160;
    static constexpr size_t MAX_VLP_CORE = 255;
    static constexpr size_t MAX_R1 = 120000;

    std::vector<i64> v_vals;
    std::vector<uint8_t> v_bp;
    std::vector<int> v_fanout;
    std::vector<uint16_t> v_dag_idx;
    std::vector<uint16_t> v_step;
    std::vector<i64> v_sorted;
    std::unordered_set<i64> base_val_set;
    std::unordered_map<i64, uint8_t> base_bp_map;

    std::vector<uint64_t> r1_vals;
    std::vector<uint32_t> r1_recipes;
    std::vector<uint16_t> r1_max_step;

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

    inline int r1_bp(uint32_t r1_idx) const { return static_cast<int>((r1_recipes[r1_idx] >> 18) & 15U); }
    inline int r1_fan(uint32_t r1_idx) const { return static_cast<int>((r1_recipes[r1_idx] >> 22) & 1023U); }
    inline uint16_t r2_max_step(uint32_t rec) const {
        uint32_t r1i = rec & 0xFFFFFU;
        uint8_t vi = static_cast<uint8_t>((rec >> 20) & 0xFFU);
        return std::max(r1_max_step[r1i], v_step[vi]);
    }
    inline uint16_t e1_r3_max_step(const SharedGbWorkspace& ws, uint32_t r2i, uint8_t opv) const {
        uint8_t vi = static_cast<uint8_t>(opv & 0x3FU);
        return std::max(r2_max_step(ws.recipes[r2i]), v_step[vi]);
    }
    inline bool v_ok(uint8_t vi, const NodeBitset384& forb) const {
        return !forb.test(static_cast<int>(v_dag_idx[vi]));
    }
    inline bool r1_ok(uint32_t r1i, const NodeBitset384& forb) const {
        uint32_t rec = r1_recipes[r1i];
        return !forb.test(static_cast<int>(v_dag_idx[rec & 0xFFU])) &&
               !forb.test(static_cast<int>(v_dag_idx[(rec >> 8) & 0xFFU]));
    }
    inline bool r2_ok(uint32_t r2rec, const NodeBitset384& forb) const {
        uint32_t r1i = r2rec & 0xFFFFFU;
        uint8_t vi = static_cast<uint8_t>((r2rec >> 20) & 0xFFU);
        return !forb.test(static_cast<int>(v_dag_idx[vi])) && r1_ok(r1i, forb);
    }
    inline bool e1_r3_ok(const SharedGbWorkspace& ws, size_t idx4, const NodeBitset384& forb) const {
        uint32_t r2i = ws.r4_r3idx[idx4];
        uint8_t vi = static_cast<uint8_t>(ws.r4_opv[idx4] & 0x3FU);
        return !forb.test(static_cast<int>(v_dag_idx[vi])) && r2_ok(ws.recipes[r2i], forb);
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

    bool emit_e1_r3(const SharedGbWorkspace& ws, size_t idx4, i64 vl,
                    std::vector<RepairStep>& out) const {
        if (idx4 >= ws.r4_size) return false;
        uint64_t val = ws.r4_vals[idx4];
        uint32_t r2i = ws.r4_r3idx[idx4];
        uint8_t opv = ws.r4_opv[idx4];
        uint8_t vi = static_cast<uint8_t>(opv & 0x3FU);
        uint8_t op = static_cast<uint8_t>((opv >> 6) & 3U);
        if (r2i >= ws.table_size || vi >= v_vals.size()) return false;
        emit_r2(ws.vals[r2i], ws.recipes[r2i], out);
        i64 a = static_cast<i64>(ws.vals[r2i]);
        i64 b = v_vals[vi];
        i64 chk = 0;
        if (op == OP_ADD) {
            if (!eval_op_safe(OP_ADD, a, b, vl, chk) || chk != static_cast<i64>(val)) return false;
            out.push_back(RepairStep{chk, a, b, OP_ADD});
        } else if (op == OP_MUL) {
            if (!eval_op_safe(OP_MUL, a, b, vl, chk) || chk != static_cast<i64>(val)) return false;
            out.push_back(RepairStep{chk, a, b, OP_MUL});
        } else if (op == OP_SUB) {
            if (a > b && a - b == static_cast<i64>(val)) {
                out.push_back(RepairStep{static_cast<i64>(val), a, b, OP_SUB});
            } else if (b > a && b - a == static_cast<i64>(val)) {
                out.push_back(RepairStep{static_cast<i64>(val), b, a, OP_SUB});
            } else {
                return false;
            }
        } else {
            if (b > 0 && (a % b) == 0 && (a / b) == static_cast<i64>(val)) {
                out.push_back(RepairStep{static_cast<i64>(val), a, b, OP_DIV});
            } else if (a > 0 && (b % a) == 0 && (b / a) == static_cast<i64>(val)) {
                out.push_back(RepairStep{static_cast<i64>(val), b, a, OP_DIV});
            } else {
                return false;
            }
        }
        return true;
    }

    inline int probe_vr1(const SharedGbWorkspace& ws, uint64_t x, uint32_t& tag_out) const {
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
                                 size_t r2_cap, size_t e1_r3_cap, int num_threads,
                                 SharedGbWorkspace& ws, Engine1Context& e1,
                                 bool prefer_earliest_step = false) {
    const int N = static_cast<int>(d_base.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;

    e1.v_vals.clear(); e1.v_bp.clear(); e1.v_fanout.clear();
    e1.v_dag_idx.clear(); e1.v_step.clear();
    e1.base_val_set.clear(); e1.base_bp_map.clear();
    e1.r1_vals.clear(); e1.r1_recipes.clear(); e1.r1_max_step.clear();
    ws.table_size = 0;
    ws.r4_size = 0;

    std::vector<int> fanout(N, 0);
    for (int u = n_sv; u < N; ++u) {
        ++fanout[d_base[u].p1];
        if (d_base[u].p2 != d_base[u].p1) ++fanout[d_base[u].p2];
    }

    e1.base_val_set.reserve(N * 2 + 16);
    e1.base_bp_map.reserve(N * 2 + 16);
    struct NodeCand { int prio; int idx; uint8_t bp; int fan; i64 val; };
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
            int prio = 0;
            if (prefer_earliest_step) {
                // Keep starting values first, then earliest/high-fanout nodes so nv_core (0..63) has earliest deps!
                prio = (u < n_sv) ? 2000000 : (1000000 - u * 16 + fanout[u] * 128 + (bp == 0 ? 64 : 0));
            } else {
                prio = (u < n_sv) ? 1000000 : (bp_prio + fanout[u] * 256);
            }
            cands.push_back(NodeCand{prio, u, bp, fanout[u], v});
        }
    }
    if (prefer_earliest_step) {
        // Partition: first 64 earliest/highest-fanout for E1_R3 core, plus broad coverage up to 255!
        std::sort(cands.begin(), cands.end(), [](const NodeCand& a, const NodeCand& b) {
            if (a.prio != b.prio) return a.prio > b.prio;
            return a.idx < b.idx;
        });
        if (cands.size() > Engine1Context::MAX_VLP_CORE) {
            // Keep top 192 by priority (all sv + earliest/shared nodes) + 63 strided from remainder (late non-desc!)
            std::vector<NodeCand> picked;
            picked.reserve(Engine1Context::MAX_VLP_CORE);
            const size_t head_k = 192;
            for (size_t i = 0; i < head_k; ++i) picked.push_back(cands[i]);
            const size_t rem_n = cands.size() - head_k;
            const size_t tail_k = Engine1Context::MAX_VLP_CORE - head_k;
            for (size_t i = 0; i < tail_k; ++i) {
                picked.push_back(cands[head_k + (i * rem_n) / tail_k]);
            }
            cands.swap(picked);
        }
    } else {
        std::sort(cands.begin(), cands.end(), [](const NodeCand& a, const NodeCand& b) {
            if (a.prio != b.prio) return a.prio > b.prio;
            return a.idx < b.idx;
        });
    }
    const size_t max_v_lim = prefer_earliest_step ? Engine1Context::MAX_VLP_CORE : Engine1Context::MAX_VLP;
    const size_t nv = std::min<size_t>(cands.size(), max_v_lim);
    e1.v_vals.reserve(nv); e1.v_bp.reserve(nv); e1.v_fanout.reserve(nv);
    e1.v_dag_idx.reserve(nv); e1.v_step.reserve(nv);
    for (size_t i = 0; i < nv; ++i) {
        e1.v_vals.push_back(cands[i].val);
        e1.v_bp.push_back(cands[i].bp);
        e1.v_fanout.push_back(cands[i].fan);
        e1.v_dag_idx.push_back(static_cast<uint16_t>(cands[i].idx));
        e1.v_step.push_back(cands[i].idx < n_sv ? static_cast<uint16_t>(0)
                                                : static_cast<uint16_t>(cands[i].idx));
    }
    e1.v_sorted = e1.v_vals;
    std::sort(e1.v_sorted.begin(), e1.v_sorted.end());

    ws.bloom_e1.clear();
    ws.map_e1.clear();
    for (size_t i = 0; i < nv; ++i) {
        u64 uv = static_cast<u64>(e1.v_vals[i]);
        ws.bloom_e1.add(uv);
        ws.map_e1.insert_if_absent(uv, static_cast<uint32_t>(i));
    }

    struct R1Tmp { uint64_t val; uint32_t rec; uint16_t mstep; int score; };
    std::vector<R1Tmp> r1_raw;
    r1_raw.reserve(std::min<size_t>(nv * nv * 3 + 64, 220000));
    auto try_add_r1 = [&](i64 val, uint8_t u, uint8_t v, uint8_t op) {
        uint32_t dummy = 0;
        if (!prefer_earliest_step && ws.bloom_e1.may_have(static_cast<u64>(val)) &&
            ws.map_e1.find(static_cast<u64>(val), dummy)) return;
        uint8_t bp = static_cast<uint8_t>(std::min<int>(15, e1.v_bp[u] + e1.v_bp[v]));
        uint16_t fan = static_cast<uint16_t>(std::min<int>(1023, e1.v_fanout[u] + e1.v_fanout[v]));
        uint32_t rec = Engine1Context::pack_r1(u, v, op, bp, fan);
        uint16_t ms = std::max(e1.v_step[u], e1.v_step[v]);
        int sc = static_cast<int>(bp) * 2048 - static_cast<int>(fan);
        r1_raw.push_back(R1Tmp{static_cast<uint64_t>(val), rec, ms, sc});
    };
    for (size_t i = 0; i < nv; ++i) {
        i64 a = e1.v_vals[i], out = 0;
        uint8_t ui = static_cast<uint8_t>(i);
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
    if (prefer_earliest_step) {
        std::sort(r1_raw.begin(), r1_raw.end(), [](const R1Tmp& x, const R1Tmp& y) {
            if (x.val != y.val) return x.val < y.val;
            if (x.mstep != y.mstep) return x.mstep < y.mstep;
            if (x.score != y.score) return x.score < y.score;
            return x.rec < y.rec;
        });
    } else {
        std::sort(r1_raw.begin(), r1_raw.end(), [](const R1Tmp& x, const R1Tmp& y) {
            if (x.val != y.val) return x.val < y.val;
            if (x.score != y.score) return x.score < y.score;
            return x.rec < y.rec;
        });
    }
    size_t r1_u = 0;
    for (size_t k = 0; k < r1_raw.size(); ++k) {
        if (k > 0 && r1_raw[k].val == r1_raw[k - 1].val) continue;
        r1_raw[r1_u++] = r1_raw[k];
    }
    r1_raw.resize(r1_u);

    const size_t r1_lim = prefer_earliest_step ? std::min<size_t>(Engine1Context::MAX_R1, 90000ULL)
                                               : Engine1Context::MAX_R1;
    const size_t keep_r1 = std::min(r1_u, r1_lim);
    e1.r1_vals.reserve(keep_r1); e1.r1_recipes.reserve(keep_r1); e1.r1_max_step.reserve(keep_r1);
    for (size_t k = 0; k < keep_r1; ++k) {
        size_t idx = (keep_r1 == r1_u) ? k : ((k * r1_u) / keep_r1);
        uint32_t r1_id = static_cast<uint32_t>(e1.r1_vals.size());
        e1.r1_vals.push_back(r1_raw[idx].val);
        e1.r1_recipes.push_back(r1_raw[idx].rec);
        e1.r1_max_step.push_back(r1_raw[idx].mstep);
        ws.bloom_e1.add(r1_raw[idx].val);
        ws.map_e1.insert_if_absent(r1_raw[idx].val, 0x80000000U | r1_id);
    }

    const size_t nr1 = e1.r1_vals.size();
    if (nr1 == 0 || nv == 0) return true;

    const int T = std::max(1, std::min(num_threads, SharedGbWorkspace::MAX_THREADS));
    std::vector<std::array<size_t, NUM_BUCKETS>> t_cnt(T);
    for (int t = 0; t < T; ++t) t_cnt[t].fill(0);

    const i64* v_ptr = e1.v_vals.data();
    const uint64_t* r1_ptr = e1.r1_vals.data();
    const i128 vl128 = static_cast<i128>(vl);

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
    for (int t = 0; t < T; ++t) for (size_t b = 0; b < NUM_BUCKETS; ++b) total_cnt[b] += t_cnt[t][b];

    const size_t safe_r2_cap = std::min(r2_cap, ws.plan.eff_r2_cap);
    std::array<size_t, NUM_BUCKETS> quota{};
    std::array<uint32_t, NUM_BUCKETS> thresh{};
    compute_stratified_quotas(total_cnt, safe_r2_cap, max_target, quota, thresh);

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

    const size_t actual_cap = ws.safe_resize_primary(cur_off);
    if (actual_cap < cur_off) {
        // Clamp thread limits safely if budget forced smaller allocation
        for (int t = 0; t < T; ++t) {
            for (size_t b = 0; b < NUM_BUCKETS; ++b) {
                t_off[t][b] = std::min(t_off[t][b], actual_cap);
                t_lim[t][b] = std::min(t_lim[t][b], actual_cap);
            }
        }
        for (size_t b = 0; b <= NUM_BUCKETS; ++b) b_off[b] = std::min(b_off[b], actual_cap);
    }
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
            size_t p_idx = pos[b];
            std::memcpy(out_v + p_idx, bv.data() + static_cast<size_t>(b) * BUF_K, n * sizeof(uint64_t));
            std::memcpy(out_r + p_idx, br.data() + static_cast<size_t>(b) * BUF_K, n * sizeof(uint32_t));
            pos[b] = p_idx + n;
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

    const int sort_T = std::min(T, ws.plan.sort_threads);
    const size_t lsd_max = ws.plan.lsd_max;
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
            sort_bucket_bounded_ram12(out_v + base, out_r + base, n, lsd_max, sc.tmp_v, sc.tmp_r, sc.hist);
            size_t dst = 0;
            uint64_t* bv = out_v + base;
            uint32_t* br = out_r + base;
            for (size_t i = 0; i < n; ) {
                size_t j = i + 1;
                uint32_t best_rec = br[i];
                if (j < n && bv[j] == bv[i]) {
                    if (prefer_earliest_step) {
                        uint16_t best_ms = e1.r2_max_step(best_rec);
                        int best_p = e1.r2_prio(best_rec);
                        while (j < n && bv[j] == bv[i]) {
                            uint16_t ms_j = e1.r2_max_step(br[j]);
                            int p_j = e1.r2_prio(br[j]);
                            if (ms_j < best_ms || (ms_j == best_ms && (p_j < best_p || (p_j == best_p && br[j] < best_rec)))) {
                                best_ms = ms_j;
                                best_p = p_j;
                                best_rec = br[j];
                            }
                            ++j;
                        }
                    } else {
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
                }
                bv[dst] = bv[i];
                br[dst] = best_rec;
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

    // Optional Stratified E1_R3 = E1_R2_strat op V_core (reusing ws.r4_* buffer at 0 extra RAM!)
    if (e1_r3_cap > 0 && ws.table_size > 0) {
        const size_t nv_core = std::min<size_t>(nv, prefer_earliest_step ? 64ULL : 45ULL);
        const size_t want_seeds = std::max<size_t>(
            1024ULL, static_cast<size_t>(static_cast<double>(e1_r3_cap) / std::max(1.0, static_cast<double>(nv_core) * 1.4)));
        std::vector<uint32_t> seed_idx;
        if (ws.table_size <= want_seeds) {
            seed_idx.resize(ws.table_size);
            std::iota(seed_idx.begin(), seed_idx.end(), 0U);
        } else {
            seed_idx.reserve(want_seeds);
            for (size_t k = 0; k < want_seeds; ++k) {
                seed_idx.push_back(static_cast<uint32_t>((static_cast<u128>(k) * ws.table_size) / want_seeds));
            }
        }
        const size_t nseed = seed_idx.size();
        for (int t = 0; t < T; ++t) t_cnt[t].fill(0);
#ifdef _OPENMP
#pragma omp parallel num_threads(T)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
#else
            int tid = 0;
#endif
            size_t lo = (nseed * static_cast<size_t>(tid)) / static_cast<size_t>(T);
            size_t hi = (nseed * static_cast<size_t>(tid + 1)) / static_cast<size_t>(T);
            auto& cnt = t_cnt[tid];
            for (size_t si = lo; si < hi; ++si) {
                i64 a = static_cast<i64>(out_v[seed_idx[si]]);
                for (size_t vi = 0; vi < nv_core; ++vi) {
                    i64 b = v_ptr[vi];
                    i128 s = static_cast<i128>(a) + b;
                    if (s <= vl128) ++cnt[val_bucket_512(static_cast<uint64_t>(s))];
                    if (a > b) ++cnt[val_bucket_512(static_cast<uint64_t>(a - b))];
                    else if (b > a) ++cnt[val_bucket_512(static_cast<uint64_t>(b - a))];
                    if (a > 1 && b > 1) {
                        i128 m = static_cast<i128>(a) * b;
                        if (m <= vl128) ++cnt[val_bucket_512(static_cast<uint64_t>(m))];
                        if ((a % b) == 0) ++cnt[val_bucket_512(static_cast<uint64_t>(a / b))];
                        if ((b % a) == 0) ++cnt[val_bucket_512(static_cast<uint64_t>(b / a))];
                    }
                }
            }
        }
        total_cnt.fill(0);
        for (int t = 0; t < T; ++t) for (size_t b = 0; b < NUM_BUCKETS; ++b) total_cnt[b] += t_cnt[t][b];
        // Decoupled from eff_r4_cap: gate cleanly on eff_r3_cap & table_budget_bytes!
        const size_t cap_r3_e1 = (ws.plan.eff_r3_cap > 0) ? std::min(e1_r3_cap, ws.plan.eff_r3_cap) : 0ULL;
        compute_stratified_quotas(total_cnt, cap_r3_e1, max_target, quota, thresh);

        cur_off = 0;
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
        const size_t act4 = (cur_off > 0) ? ws.safe_resize_r4(cur_off) : 0;
        if (act4 > 0) {
            if (act4 < cur_off) {
                for (int t = 0; t < T; ++t) {
                    for (size_t b = 0; b < NUM_BUCKETS; ++b) {
                        t_off[t][b] = std::min(t_off[t][b], act4);
                        t_lim[t][b] = std::min(t_lim[t][b], act4);
                    }
                }
                for (size_t b = 0; b <= NUM_BUCKETS; ++b) b_off[b] = std::min(b_off[b], act4);
            }
            uint64_t* o4v = ws.r4_vals.data();
            uint32_t* o4r = ws.r4_r3idx.data();
            uint8_t* o4b = ws.r4_opv.data();
#ifdef _OPENMP
#pragma omp parallel num_threads(T)
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
#else
                int tid = 0;
#endif
                size_t lo = (nseed * static_cast<size_t>(tid)) / static_cast<size_t>(T);
                size_t hi = (nseed * static_cast<size_t>(tid + 1)) / static_cast<size_t>(T);
                static constexpr size_t BUF_K = 16;
                std::vector<uint64_t> bv(NUM_BUCKETS * BUF_K);
                std::vector<uint32_t> br(NUM_BUCKETS * BUF_K);
                std::vector<uint8_t> bb(NUM_BUCKETS * BUF_K);
                std::array<uint8_t, NUM_BUCKETS> blen{};
                auto pos = t_off[tid];
                const auto& lim = t_lim[tid];
                auto flush_b = [&](uint32_t b) {
                    uint8_t n = blen[b];
                    if (!n) return;
                    size_t p_idx = pos[b];
                    std::memcpy(o4v + p_idx, bv.data() + static_cast<size_t>(b) * BUF_K, n * sizeof(uint64_t));
                    std::memcpy(o4r + p_idx, br.data() + static_cast<size_t>(b) * BUF_K, n * sizeof(uint32_t));
                    std::memcpy(o4b + p_idx, bb.data() + static_cast<size_t>(b) * BUF_K, n * sizeof(uint8_t));
                    pos[b] = p_idx + n;
                    blen[b] = 0;
                };
                auto emit4 = [&](uint64_t v, uint32_t r2i, uint8_t opv) {
                    uint32_t b = val_bucket_512(v);
                    if (pos[b] + blen[b] >= lim[b]) return;
                    uint32_t th = thresh[b];
                    if (th < 65536U && static_cast<uint32_t>(splitmix64(v) & 0xFFFFULL) >= th) return;
                    uint8_t idx = blen[b]++;
                    bv[static_cast<size_t>(b) * BUF_K + idx] = v;
                    br[static_cast<size_t>(b) * BUF_K + idx] = r2i;
                    bb[static_cast<size_t>(b) * BUF_K + idx] = opv;
                    if (blen[b] == BUF_K) flush_b(b);
                };
                for (size_t si = lo; si < hi; ++si) {
                    uint32_t r2i = seed_idx[si];
                    i64 a = static_cast<i64>(out_v[r2i]);
                    for (size_t vi = 0; vi < nv_core; ++vi) {
                        i64 b = v_ptr[vi];
                        uint8_t v6 = static_cast<uint8_t>(vi & 0x3FU);
                        i128 s = static_cast<i128>(a) + b;
                        if (s <= vl128) emit4(static_cast<uint64_t>(s), r2i, static_cast<uint8_t>((OP_ADD << 6) | v6));
                        if (a > b) emit4(static_cast<uint64_t>(a - b), r2i, static_cast<uint8_t>((OP_SUB << 6) | v6));
                        else if (b > a) emit4(static_cast<uint64_t>(b - a), r2i, static_cast<uint8_t>((OP_SUB << 6) | v6));
                        if (a > 1 && b > 1) {
                            i128 m = static_cast<i128>(a) * b;
                            if (m <= vl128) emit4(static_cast<uint64_t>(m), r2i, static_cast<uint8_t>((OP_MUL << 6) | v6));
                            if ((a % b) == 0) emit4(static_cast<uint64_t>(a / b), r2i, static_cast<uint8_t>((OP_DIV << 6) | v6));
                            if ((b % a) == 0) emit4(static_cast<uint64_t>(b / a), r2i, static_cast<uint8_t>((OP_DIV << 6) | v6));
                        }
                    }
                }
                for (uint32_t b = 0; b < NUM_BUCKETS; ++b) {
                    flush_b(b);
                    t_written[tid][b] = pos[b] - t_off[tid][b];
                }
            }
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
                    size_t base = b_off[b], n = 0;
                    for (int t = 0; t < T; ++t) {
                        size_t w = t_written[t][b];
                        if (w == 0) continue;
                        size_t src = t_off[t][b];
                        if (src != base + n) {
                            std::memmove(o4v + base + n, o4v + src, w * sizeof(uint64_t));
                            std::memmove(o4r + base + n, o4r + src, w * sizeof(uint32_t));
                            std::memmove(o4b + base + n, o4b + src, w * sizeof(uint8_t));
                        }
                        n += w;
                    }
                    if (n == 0) { uniq_len[b] = 0; continue; }
                    sort_bucket_bounded_ram13(o4v + base, o4r + base, o4b + base, n, lsd_max,
                                              sc.tmp_v, sc.tmp_r, sc.tmp_b, sc.hist);
                    size_t dst = 0;
                    uint64_t* bv = o4v + base;
                    uint32_t* br = o4r + base;
                    uint8_t* bb = o4b + base;
                    for (size_t i = 0; i < n; ) {
                        size_t j = i + 1;
                        uint32_t best_r = br[i];
                        uint8_t best_b = bb[i];
                        if (prefer_earliest_step && j < n && bv[j] == bv[i]) {
                            uint16_t best_ms = e1.e1_r3_max_step(ws, best_r, best_b);
                            while (j < n && bv[j] == bv[i]) {
                                uint16_t ms_j = e1.e1_r3_max_step(ws, br[j], bb[j]);
                                if (ms_j < best_ms ||
                                    (ms_j == best_ms && (br[j] < best_r || (br[j] == best_r && bb[j] < best_b)))) {
                                    best_ms = ms_j;
                                    best_r = br[j];
                                    best_b = bb[j];
                                }
                                ++j;
                            }
                        } else {
                            while (j < n && bv[j] == bv[i]) {
                                if (br[j] < best_r || (br[j] == best_r && bb[j] < best_b)) {
                                    best_r = br[j]; best_b = bb[j];
                                }
                                ++j;
                            }
                        }
                        bv[dst] = bv[i]; br[dst] = best_r; bb[dst] = best_b;
                        ++dst;
                        i = j;
                    }
                    uniq_len[b] = dst;
                }
            }
            size_t tot4 = 0;
            for (size_t b = 0; b < NUM_BUCKETS; ++b) {
                size_t u = uniq_len[b];
                if (u == 0) continue;
                size_t src = b_off[b];
                if (src != tot4) {
                    std::memmove(o4v + tot4, o4v + src, u * sizeof(uint64_t));
                    std::memmove(o4r + tot4, o4r + src, u * sizeof(uint32_t));
                    std::memmove(o4b + tot4, o4b + src, u * sizeof(uint8_t));
                }
                tot4 += u;
            }
            ws.r4_size = tot4;
        }
    }
    return true;
}

static void run_engine1_mitm(const Puzzle& p, const std::vector<i64>& targets,
                             const std::vector<int>& budgets,
                             const SharedGbWorkspace& ws, const Engine1Context& e1,
                             int num_threads, int max_div_transforms,
                             std::chrono::steady_clock::time_point deadline,
                             std::vector<std::vector<DagChainCand>>& topk_out,
                             bool enable_bal_r2r2 = true) {
    const size_t NT = targets.size();
    const i64 vl = p.value_limit;
    const i128 vl128 = static_cast<i128>(vl);
    const size_t N2 = ws.table_size;
    const uint64_t* S = ws.vals.data();
    const uint32_t* R2 = ws.recipes.data();
    const size_t N3 = ws.r4_size;
    const uint64_t* S3 = ws.r4_vals.data();
    const size_t N1 = e1.r1_vals.size();
    const uint64_t* S1 = e1.r1_vals.data();

    topk_out.assign(NT, {});
    if (NT == 0) return;

    static constexpr size_t K_KEEP = 6;
    auto insert_topk = [&](std::vector<DagChainCand>& vec, int budget, int cost,
                           int bp_sc, std::vector<RepairStep>&& steps,
                           bool is_bal_r2r2 = false) {
        if (cost > budget) return;
        for (const auto& ex : vec) {
            if (ex.cost == cost && ex.steps.size() == steps.size()) {
                bool same = true;
                for (size_t k = 0; k < steps.size(); ++k) {
                    if (ex.steps[k].val != steps[k].val || ex.steps[k].op != steps[k].op) { same = false; break; }
                }
                if (same) return;
            }
        }
        vec.push_back(DagChainCand{cost, bp_sc, false, is_bal_r2r2, std::move(steps)});
        if (vec.size() > K_KEEP) {
            std::sort(vec.begin(), vec.end(), [](const DagChainCand& a, const DagChainCand& b) {
                if (a.cost != b.cost) return a.cost < b.cost;
                if (a.bp_score != b.bp_score) return a.bp_score < b.bp_score;
                return a.steps.size() < b.steps.size();
            });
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
                          const std::vector<RepairStep>& raw, bool is_bal_r2r2 = false) {
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(e1.base_val_set, T, vl, raw, clean);
        if (c <= budget) {
            int bp = e1.chain_bp_score(clean);
            insert_topk(local, budget, c, bp, std::move(clean), is_bal_r2r2);
        }
    };

    struct XForm { i64 X; i64 d; int div_op; };
    std::vector<std::vector<XForm>> xforms(NT);
    for (size_t ti = 0; ti < NT; ++ti) {
        i64 T = targets[ti];
        xforms[ti].push_back(XForm{T, 1, 0});
        if (budgets[ti] >= 5) {
            for (i64 d : e1.v_sorted) {
                if (d < 2) continue;
                if (d > 16) break;
                i128 xd = static_cast<i128>(T) * d;
                if (xd > vl128) break;
                xforms[ti].push_back(XForm{static_cast<i64>(xd), d, 1});
                if (static_cast<int>(xforms[ti].size()) >= 1 + max_div_transforms) break;
            }
        }
    }

    struct FastJob { size_t ti; size_t xi; };
    std::vector<FastJob> fast_jobs;
    for (size_t ti = 0; ti < NT; ++ti) {
        if (budgets[ti] < 0) continue;
        for (size_t xi = 0; xi < xforms[ti].size(); ++xi) fast_jobs.push_back(FastJob{ti, xi});
    }
    std::vector<std::vector<DagChainCand>> fast_res(fast_jobs.size());
    const int T_threads = std::max(1, std::min(num_threads, SharedGbWorkspace::MAX_THREADS));

#ifdef _OPENMP
#pragma omp parallel for num_threads(T_threads) schedule(dynamic, 1)
#endif
    for (int64_t ji = 0; ji < static_cast<int64_t>(fast_jobs.size()); ++ji) {
        if (std::chrono::steady_clock::now() >= deadline) continue;
        const auto& job = fast_jobs[static_cast<size_t>(ji)];
        const i64 T = targets[job.ti];
        const int budget = budgets[job.ti];
        const XForm xf = xforms[job.ti][job.xi];
        const i64 X = xf.X, d = xf.d;
        auto& loc = fast_res[static_cast<size_t>(ji)];
        std::vector<RepairStep> raw;
        raw.reserve(12);

        auto finish_x = [&](i64 val_x) {
            if (d > 1) raw.push_back(RepairStep{T, val_x, d, OP_DIV});
            commit_raw(loc, T, budget, raw);
        };

        // 0..1-op
        uint32_t tag = 0;
        int rc = e1.probe_vr1(ws, static_cast<uint64_t>(X), tag);
        if (rc >= 0 && rc + xf.div_op <= budget) {
            raw.clear(); e1.emit_vr1_tag(tag, raw); finish_x(X);
        }
        // 2-op: X in E1_R2
        uint32_t r2rec = 0;
        if (2 + xf.div_op <= budget && ws.binary_search_primary(static_cast<uint64_t>(X), r2rec)) {
            raw.clear(); e1.emit_r2(static_cast<uint64_t>(X), r2rec, raw); finish_x(X);
        }
        // 3-op: X in E1_R3 or E1_R2 op V_lp
        size_t idx3 = 0;
        if (3 + xf.div_op <= budget && N3 > 0 && ws.binary_search_r4(static_cast<uint64_t>(X), idx3)) {
            raw.clear();
            if (e1.emit_e1_r3(ws, idx3, vl, raw)) finish_x(X);
        }
        if (3 + xf.div_op <= budget && N2 > 0) {
            for (i64 v : e1.v_vals) {
                if (X > v && ws.binary_search_primary(static_cast<uint64_t>(X - v), r2rec)) {
                    raw.clear(); e1.emit_r2(static_cast<uint64_t>(X - v), r2rec, raw);
                    raw.push_back(RepairStep{X, X - v, v, OP_ADD}); finish_x(X);
                }
                if (static_cast<i128>(X) + v <= vl128 && ws.binary_search_primary(static_cast<uint64_t>(X + v), r2rec)) {
                    raw.clear(); e1.emit_r2(static_cast<uint64_t>(X + v), r2rec, raw);
                    raw.push_back(RepairStep{X, X + v, v, OP_SUB}); finish_x(X);
                }
                if (v > X && ws.binary_search_primary(static_cast<uint64_t>(v - X), r2rec)) {
                    raw.clear(); e1.emit_r2(static_cast<uint64_t>(v - X), r2rec, raw);
                    raw.push_back(RepairStep{X, v, v - X, OP_SUB}); finish_x(X);
                }
                if (v > 1 && (X % v) == 0 && ws.binary_search_primary(static_cast<uint64_t>(X / v), r2rec)) {
                    raw.clear(); e1.emit_r2(static_cast<uint64_t>(X / v), r2rec, raw);
                    raw.push_back(RepairStep{X, X / v, v, OP_MUL}); finish_x(X);
                }
                if (v > 1 && static_cast<i128>(X) * v <= vl128 && ws.binary_search_primary(static_cast<uint64_t>(X * v), r2rec)) {
                    raw.clear(); e1.emit_r2(static_cast<uint64_t>(X * v), r2rec, raw);
                    raw.push_back(RepairStep{X, X * v, v, OP_DIV}); finish_x(X);
                }
            }
        }
        // 4-op: E1_R3 op V_lp
        if (4 + xf.div_op <= budget && N3 > 0) {
            for (i64 v : e1.v_vals) {
                if (X > v && ws.binary_search_r4(static_cast<uint64_t>(X - v), idx3)) {
                    raw.clear();
                    if (e1.emit_e1_r3(ws, idx3, vl, raw)) { raw.push_back(RepairStep{X, X - v, v, OP_ADD}); finish_x(X); }
                }
                if (static_cast<i128>(X) + v <= vl128 && ws.binary_search_r4(static_cast<uint64_t>(X + v), idx3)) {
                    raw.clear();
                    if (e1.emit_e1_r3(ws, idx3, vl, raw)) { raw.push_back(RepairStep{X, X + v, v, OP_SUB}); finish_x(X); }
                }
                if (v > X && ws.binary_search_r4(static_cast<uint64_t>(v - X), idx3)) {
                    raw.clear();
                    if (e1.emit_e1_r3(ws, idx3, vl, raw)) { raw.push_back(RepairStep{X, v, v - X, OP_SUB}); finish_x(X); }
                }
                if (v > 1 && (X % v) == 0 && ws.binary_search_r4(static_cast<uint64_t>(X / v), idx3)) {
                    raw.clear();
                    if (e1.emit_e1_r3(ws, idx3, vl, raw)) { raw.push_back(RepairStep{X, X / v, v, OP_MUL}); finish_x(X); }
                }
                if (v > 1 && static_cast<i128>(X) * v <= vl128 && ws.binary_search_r4(static_cast<uint64_t>(X * v), idx3)) {
                    raw.clear();
                    if (e1.emit_e1_r3(ws, idx3, vl, raw)) { raw.push_back(RepairStep{X, X * v, v, OP_DIV}); finish_x(X); }
                }
            }
        }
        // 3..5-op R1 op R1
        if (N1 > 0 && 3 + xf.div_op <= budget) {
            auto probe_r1r1 = [&](size_t i, size_t j, uint8_t mid_op, i128 mid_v) {
                if (mid_v < 1 || mid_v > vl128) return;
                i64 mv = static_cast<i64>(mid_v);
                if (mv == X) {
                    raw.clear(); e1.emit_r1(static_cast<uint32_t>(i), raw);
                    if (j != i) e1.emit_r1(static_cast<uint32_t>(j), raw);
                    raw.push_back(RepairStep{X, static_cast<i64>(S1[i]), static_cast<i64>(S1[j]), mid_op});
                    finish_x(X);
                    return;
                }
                i64 rem = (mv < X) ? (X - mv) : (mv - X);
                uint32_t rtag = 0;
                int c_rem = e1.probe_vr1(ws, static_cast<uint64_t>(rem), rtag);
                if (c_rem >= 0 && 4 + c_rem + xf.div_op <= budget) {
                    raw.clear(); e1.emit_r1(static_cast<uint32_t>(i), raw);
                    if (j != i) e1.emit_r1(static_cast<uint32_t>(j), raw);
                    raw.push_back(RepairStep{mv, static_cast<i64>(S1[i]), static_cast<i64>(S1[j]), mid_op});
                    e1.emit_vr1_tag(rtag, raw);
                    raw.push_back(RepairStep{X, mv, rem, (mv < X) ? OP_ADD : OP_SUB});
                    finish_x(X);
                }
            };
            i64 rt = exact_isqrt(X);
            size_t j = N1 - 1;
            for (size_t i = 0; i < N1 && static_cast<i64>(S1[i]) <= rt; ++i) {
                while (j > i && static_cast<i128>(S1[i]) * S1[j] > X) --j;
                probe_r1r1(i, j, OP_MUL, static_cast<i128>(S1[i]) * S1[j]);
                if (j + 1 < N1) probe_r1r1(i, j + 1, OP_MUL, static_cast<i128>(S1[i]) * S1[j + 1]);
            }
            j = N1 - 1;
            for (size_t i = 0; i < N1 && static_cast<i64>(S1[i]) <= X / 2; ++i) {
                while (j > i && static_cast<i128>(S1[i]) + S1[j] > X) --j;
                probe_r1r1(i, j, OP_ADD, static_cast<i128>(S1[i]) + S1[j]);
                if (j + 1 < N1) probe_r1r1(i, j + 1, OP_ADD, static_cast<i128>(S1[i]) + S1[j + 1]);
            }
            j = 0;
            for (size_t i = 0; i < N1 && static_cast<i128>(S1[i]) + X <= vl128; ++i) {
                uint64_t want = S1[i] + static_cast<uint64_t>(X);
                while (j < N1 && S1[j] < want) ++j;
                if (j < N1) probe_r1r1(j, i, OP_SUB, static_cast<i128>(S1[j]) - S1[i]);
                if (j > i + 1) probe_r1r1(j - 1, i, OP_SUB, static_cast<i128>(S1[j - 1]) - S1[i]);
            }
        }
        // 4..6-op E1_R2 op R1 (+ V_lp, + R1)
        if (N2 > 0 && N1 > 0 && 4 + xf.div_op <= budget) {
            auto consider_r2_r1 = [&](size_t j2, size_t i1, uint8_t mid_op, uint8_t rev_sub, i128 mid_v) {
                if (mid_v < 1 || mid_v > vl128) return;
                i64 mv = static_cast<i64>(mid_v);
                i64 a = rev_sub ? static_cast<i64>(S1[i1]) : static_cast<i64>(S[j2]);
                i64 b = rev_sub ? static_cast<i64>(S[j2]) : static_cast<i64>(S1[i1]);
                if (mv == X) {
                    raw.clear(); e1.emit_r2(S[j2], R2[j2], raw); e1.emit_r1(static_cast<uint32_t>(i1), raw);
                    raw.push_back(RepairStep{X, a, b, mid_op}); finish_x(X);
                    return;
                }
                i64 rem = (mv < X) ? (X - mv) : (mv - X);
                uint32_t rtag = 0;
                int c_rem = e1.probe_vr1(ws, static_cast<uint64_t>(rem), rtag);
                if (c_rem >= 0 && 5 + c_rem + xf.div_op <= budget) {
                    raw.clear(); e1.emit_r2(S[j2], R2[j2], raw); e1.emit_r1(static_cast<uint32_t>(i1), raw);
                    raw.push_back(RepairStep{mv, a, b, mid_op}); e1.emit_vr1_tag(rtag, raw);
                    raw.push_back(RepairStep{X, mv, rem, (mv < X) ? OP_ADD : OP_SUB}); finish_x(X);
                }
            };
            const u128 X128 = static_cast<u128>(X);
            size_t j = N2 - 1;
            for (size_t i = 0; i < N1; ++i) {
                uint64_t r1v = S1[i];
                if (r1v < 2) continue;
                u128 r1_128 = static_cast<u128>(r1v);
                if (r1_128 > X128) break;
                if (j >= 1024 && r1_128 * S[j - 1024] > X128) {
                    j = static_cast<size_t>(std::upper_bound(S, S + j + 1, static_cast<uint64_t>(X) / r1v) - S);
                    if (j > 0) --j;
                } else { while (j > 0 && r1_128 * S[j] > X128) --j; }
                consider_r2_r1(j, i, OP_MUL, 0, static_cast<i128>(S[j]) * r1v);
                if (j + 1 < N2) consider_r2_r1(j + 1, i, OP_MUL, 0, static_cast<i128>(S[j + 1]) * r1v);
            }
            j = N2 - 1;
            for (size_t i = 0; i < N1; ++i) {
                uint64_t r1v = S1[i];
                if (r1v >= static_cast<uint64_t>(X)) break;
                uint64_t want = static_cast<uint64_t>(X) - r1v;
                if (j >= 1024 && S[j - 1024] > want) {
                    j = static_cast<size_t>(std::upper_bound(S, S + j + 1, want) - S);
                    if (j > 0) --j;
                } else { while (j > 0 && S[j] > want) --j; }
                consider_r2_r1(j, i, OP_ADD, 0, static_cast<i128>(S[j]) + r1v);
                if (j + 1 < N2) consider_r2_r1(j + 1, i, OP_ADD, 0, static_cast<i128>(S[j + 1]) + r1v);
            }
            j = 0;
            for (size_t i = 0; i < N1; ++i) {
                i128 want128 = static_cast<i128>(X) + S1[i];
                if (want128 > vl128) break;
                uint64_t want = static_cast<uint64_t>(want128);
                if (j + 1024 < N2 && S[j + 1024] < want) j = static_cast<size_t>(std::lower_bound(S + j, S + N2, want) - S);
                else { while (j < N2 && S[j] < want) ++j; }
                if (j < N2) consider_r2_r1(j, i, OP_SUB, 0, static_cast<i128>(S[j]) - S1[i]);
                if (j > 0 && S[j - 1] > S1[i]) consider_r2_r1(j - 1, i, OP_SUB, 0, static_cast<i128>(S[j - 1]) - S1[i]);
            }
        }
        // 5-op: E1_R3 op R1 (exact, galloping two-pointer!)
        if (N3 > 0 && N1 > 0 && 5 + xf.div_op <= budget) {
            auto consider_r3_r1 = [&](size_t j3, size_t i1, uint8_t mid_op, uint8_t rev_sub, i128 mid_v) {
                if (mid_v != X) return;
                raw.clear();
                if (!e1.emit_e1_r3(ws, j3, vl, raw)) return;
                e1.emit_r1(static_cast<uint32_t>(i1), raw);
                i64 a = rev_sub ? static_cast<i64>(S1[i1]) : static_cast<i64>(S3[j3]);
                i64 b = rev_sub ? static_cast<i64>(S3[j3]) : static_cast<i64>(S1[i1]);
                raw.push_back(RepairStep{X, a, b, mid_op});
                finish_x(X);
            };
            const u128 X128 = static_cast<u128>(X);
            size_t j = N3 - 1;
            for (size_t i = 0; i < N1; ++i) {
                uint64_t r1v = S1[i];
                if (r1v < 2) continue;
                if (static_cast<u128>(r1v) > X128) break;
                if ((X % static_cast<i64>(r1v)) != 0) continue;
                uint64_t q = static_cast<uint64_t>(X) / r1v;
                if (j >= 1024 && S3[j - 1024] > q) {
                    j = static_cast<size_t>(std::upper_bound(S3, S3 + j + 1, q) - S3);
                    if (j > 0) --j;
                } else { while (j > 0 && S3[j] > q) --j; }
                if (S3[j] == q) consider_r3_r1(j, i, OP_MUL, 0, X);
            }
            j = N3 - 1;
            for (size_t i = 0; i < N1; ++i) {
                uint64_t r1v = S1[i];
                if (r1v >= static_cast<uint64_t>(X)) break;
                uint64_t want = static_cast<uint64_t>(X) - r1v;
                if (j >= 1024 && S3[j - 1024] > want) {
                    j = static_cast<size_t>(std::upper_bound(S3, S3 + j + 1, want) - S3);
                    if (j > 0) --j;
                } else { while (j > 0 && S3[j] > want) --j; }
                if (S3[j] == want) consider_r3_r1(j, i, OP_ADD, 0, X);
            }
            j = 0;
            for (size_t i = 0; i < N1; ++i) {
                i128 want128 = static_cast<i128>(X) + S1[i];
                if (want128 > vl128) break;
                uint64_t want = static_cast<uint64_t>(want128);
                if (j + 1024 < N3 && S3[j + 1024] < want) j = static_cast<size_t>(std::lower_bound(S3 + j, S3 + N3, want) - S3);
                else { while (j < N3 && S3[j] < want) ++j; }
                if (j < N3 && S3[j] == want) consider_r3_r1(j, i, OP_SUB, 0, X);
            }
        }
    }

    std::vector<int> cur_best(NT, INF_INT);
    for (size_t ji = 0; ji < fast_jobs.size(); ++ji) {
        size_t ti = fast_jobs[ji].ti;
        for (auto& c : fast_res[ji]) insert_topk(topk_out[ti], budgets[ti], c.cost, c.bp_score, std::move(c.steps));
    }
    for (size_t ti = 0; ti < NT; ++ti) if (!topk_out[ti].empty()) cur_best[ti] = topk_out[ti][0].cost;

    if (N2 == 0 || std::chrono::steady_clock::now() >= deadline) return;

    // Wave 2: Parallel Shared-Table Two-Pointer E1_R2 op E1_R2 (5/6/7-op) + E1_R3 op E1_R3 (7-op exact!)
    struct MassiveJob { size_t ti; size_t xi; uint8_t op_kind; int eff_budget; bool use_r3; };
    std::vector<MassiveJob> mjobs;
    for (size_t xi_pass = 0; xi_pass < 5; ++xi_pass) {
        for (size_t ti = 0; ti < NT; ++ti) {
            if (xi_pass >= xforms[ti].size()) continue;
            const auto& xf = xforms[ti][xi_pass];
            int eb = std::min(budgets[ti], cur_best[ti]);
            if (4 + xf.div_op > eb) continue;
            if (xf.div_op > 0 && cur_best[ti] <= 5) continue;
            for (uint8_t opk = 0; opk < 3; ++opk) mjobs.push_back(MassiveJob{ti, xi_pass, opk, eb, false});
            // Add exact E1_R3 op E1_R3 (7-op, or 6 with shared stem) ONLY for X == T when eb >= 6!
            if (N3 > 0 && xf.div_op == 0 && eb >= 6 && cur_best[ti] >= 7) {
                for (uint8_t opk = 0; opk < 3; ++opk) mjobs.push_back(MassiveJob{ti, xi_pass, opk, eb, true});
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
        const i64 X = xf.X, d = xf.d;
        const int eb = job.eff_budget;
        auto& loc = mres[static_cast<size_t>(ji)];
        std::vector<RepairStep> raw;
        raw.reserve(14);

        if (job.use_r3) {
            // Exact E1_R3 op E1_R3 (7-op, or 6 with shared E1_R2)
            auto check_r3 = [&](size_t ia, size_t ib, uint8_t mid_op, i128 mv128) {
                if (mv128 != X) return;
                raw.clear();
                if (!e1.emit_e1_r3(ws, ia, vl, raw)) return;
                if (ib != ia && !e1.emit_e1_r3(ws, ib, vl, raw)) return;
                raw.push_back(RepairStep{X, static_cast<i64>(S3[ia]), static_cast<i64>(S3[ib]), mid_op});
                commit_raw(loc, T, eb, raw);
            };
            if (job.op_kind == 0) {
                const uint64_t rt = static_cast<uint64_t>(exact_isqrt(X));
                const u128 X128 = static_cast<u128>(X);
                const uint64_t smax = S3[N3 - 1];
                uint64_t min_si = (smax > 0) ? (static_cast<uint64_t>(X) / smax) : 0ULL;
                if (min_si > 1) --min_si;
                size_t i_start = static_cast<size_t>(std::lower_bound(S3, S3 + N3, min_si) - S3);
                size_t j = N3 - 1;
                for (size_t i = i_start; i < N3 && S3[i] <= rt; ++i) {
                    if ((i & 65535ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                    uint64_t si = S3[i];
                    if (si < 2) continue;
                    const u128 si128 = static_cast<u128>(si);
                    if (j > i + 512 && si128 * S3[j - 512] > X128) {
                        j = static_cast<size_t>(std::upper_bound(S3 + i, S3 + j + 1, static_cast<uint64_t>(X) / si) - S3);
                        if (j > i) --j;
                    } else { while (j > i && si128 * S3[j] > X128) --j; }
                    if (si128 * S3[j] == X128) check_r3(i, j, OP_MUL, X);
                }
            } else if (job.op_kind == 1) {
                const uint64_t half_x = static_cast<uint64_t>(X / 2);
                const uint64_t smax = S3[N3 - 1];
                if (static_cast<i128>(smax) + smax >= X) {
                    uint64_t min_si = (static_cast<uint64_t>(X) > smax) ? (static_cast<uint64_t>(X) - smax) : 0ULL;
                    size_t i_start = static_cast<size_t>(std::lower_bound(S3, S3 + N3, min_si) - S3);
                    size_t j = static_cast<size_t>(std::upper_bound(S3, S3 + N3, static_cast<uint64_t>(X)) - S3);
                    if (j >= N3) j = N3 - 1;
                    for (size_t i = i_start; i < N3 && S3[i] <= half_x; ++i) {
                        if ((i & 65535ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                        uint64_t want = static_cast<uint64_t>(X) - S3[i];
                        if (j > i + 512 && S3[j - 512] > want) {
                            j = static_cast<size_t>(std::upper_bound(S3 + i, S3 + j + 1, want) - S3);
                            if (j > i) --j;
                        } else { while (j > i && S3[j] > want) --j; }
                        if (S3[j] == want) check_r3(i, j, OP_ADD, X);
                    }
                }
            } else {
                if (S3[N3 - 1] > static_cast<uint64_t>(X)) {
                    size_t j = static_cast<size_t>(std::lower_bound(S3, S3 + N3, S3[0] + static_cast<uint64_t>(X)) - S3);
                    for (size_t i = 0; i < N3; ++i) {
                        if ((i & 65535ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                        i128 want128 = static_cast<i128>(S3[i]) + X;
                        if (want128 > vl128) break;
                        uint64_t want = static_cast<uint64_t>(want128);
                        if (j + 512 < N3 && S3[j + 512] < want) j = static_cast<size_t>(std::lower_bound(S3 + j, S3 + N3, want) - S3);
                        else { while (j < N3 && S3[j] < want) ++j; }
                        if (j < N3 && S3[j] == want) check_r3(j, i, OP_SUB, X);
                        if (j >= N3) break;
                    }
                }
            }
            continue;
        }

        const bool probe_v = (5 + xf.div_op <= eb + 1);
        const bool probe_r1 = (6 + xf.div_op <= eb + 1);

        auto record_hit = [&](size_t ia, size_t ib, uint8_t mid_op, i64 mid_v,
                              bool has_rem, i64 rem_v, uint32_t rem_tag, bool rem_add) {
            const bool is_exact_bal = (!has_rem && d == 1);
            if (is_exact_bal && !enable_bal_r2r2) return;
            raw.clear();
            e1.emit_r2(S[ia], R2[ia], raw);
            if (ib != ia) e1.emit_r2(S[ib], R2[ib], raw);
            raw.push_back(RepairStep{mid_v, static_cast<i64>(S[ia]), static_cast<i64>(S[ib]), mid_op});
            if (has_rem) {
                e1.emit_vr1_tag(rem_tag, raw);
                raw.push_back(RepairStep{X, mid_v, rem_v, rem_add ? OP_ADD : OP_SUB});
            }
            if (d > 1) raw.push_back(RepairStep{T, X, d, OP_DIV});
            commit_raw(loc, T, eb, raw, is_exact_bal);
        };
        auto check_crossing = [&](size_t ia, size_t ib, uint8_t mid_op, i128 mv128) {
            if (mv128 < 1 || mv128 > vl128) return;
            i64 mv = static_cast<i64>(mv128);
            if (mv == X) { record_hit(ia, ib, mid_op, mv, false, 0, 0, false); return; }
            if (!probe_v) return;
            i64 rem = (mv < X) ? (X - mv) : (mv - X);
            if (ws.bloom_e1.may_have(static_cast<uint64_t>(rem))) {
                uint32_t tag = 0;
                if (ws.map_e1.find(static_cast<uint64_t>(rem), tag)) {
                    bool is_r1 = (tag & 0x80000000U) != 0;
                    if (!is_r1 || probe_r1) record_hit(ia, ib, mid_op, mv, true, rem, tag, mv < X);
                }
            }
        };

        if (job.op_kind == 0) {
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
                    j = static_cast<size_t>(std::upper_bound(S + i, S + j + 1, static_cast<uint64_t>(X) / si) - S);
                    if (j > i) --j;
                } else { while (j > i && si128 * S[j] > X128) --j; }
                check_crossing(i, j, OP_MUL, static_cast<i128>(si) * S[j]);
                if (j + 1 < N2) check_crossing(i, j + 1, OP_MUL, static_cast<i128>(si) * S[j + 1]);
            }
        } else if (job.op_kind == 1) {
            const uint64_t half_x = static_cast<uint64_t>(X / 2);
            const uint64_t smax = S[N2 - 1];
            if (static_cast<i128>(smax) + smax < X) {
                check_crossing(N2 - 1, N2 - 1, OP_ADD, static_cast<i128>(smax) + smax);
            } else {
                uint64_t min_si = (static_cast<uint64_t>(X) > smax) ? (static_cast<uint64_t>(X) - smax) : 0ULL;
                size_t i_start = static_cast<size_t>(std::lower_bound(S, S + N2, min_si) - S);
                if (i_start > 0) --i_start;
                size_t j = static_cast<size_t>(std::upper_bound(S, S + N2, static_cast<uint64_t>(X)) - S);
                if (j >= N2) j = N2 - 1;
                for (size_t i = i_start; i < N2 && S[i] <= half_x; ++i) {
                    if ((i & 65535ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                    const uint64_t want = static_cast<uint64_t>(X) - S[i];
                    if (j > i + 512 && S[j - 512] > want) {
                        j = static_cast<size_t>(std::upper_bound(S + i, S + j + 1, want) - S);
                        if (j > i) --j;
                    } else { while (j > i && S[j] > want) --j; }
                    check_crossing(i, j, OP_ADD, static_cast<i128>(S[i]) + S[j]);
                    if (j + 1 < N2) check_crossing(i, j + 1, OP_ADD, static_cast<i128>(S[i]) + S[j + 1]);
                }
            }
        } else {
            if (S[N2 - 1] <= static_cast<uint64_t>(X)) {
                if (S[N2 - 1] > S[0]) check_crossing(N2 - 1, 0, OP_SUB, static_cast<i128>(S[N2 - 1]) - S[0]);
            } else {
                size_t j = static_cast<size_t>(std::lower_bound(S, S + N2, S[0] + static_cast<uint64_t>(X)) - S);
                for (size_t i = 0; i < N2; ++i) {
                    if ((i & 65535ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                    i128 want128 = static_cast<i128>(S[i]) + X;
                    if (want128 > vl128) break;
                    uint64_t want = static_cast<uint64_t>(want128);
                    if (j + 512 < N2 && S[j + 512] < want) j = static_cast<size_t>(std::lower_bound(S + j, S + N2, want) - S);
                    else { while (j < N2 && S[j] < want) ++j; }
                    if (j < N2) check_crossing(j, i, OP_SUB, static_cast<i128>(S[j]) - S[i]);
                    if (j > i + 1) check_crossing(j - 1, i, OP_SUB, static_cast<i128>(S[j - 1]) - S[i]);
                    if (j >= N2) break;
                }
            }
        }
    }

    for (size_t ji = 0; ji < mjobs.size(); ++ji) {
        size_t ti = mjobs[ji].ti;
        for (auto& c : mres[ji]) {
            insert_topk(topk_out[ti], budgets[ti], c.cost, c.bp_score, std::move(c.steps), c.used_bal_r2r2);
        }
    }
}

// ============================================================================
// 7.5. Engine v3: Internal 1-Exit Shared-Core Cone MITM (`core_1exit`),
//      Balanced (2+2) 5-Op MITM (`bal_r2r2`), & Collision-Free Mini-R_2 Fallback
// ============================================================================

struct CoreRankedCand {
    int cost = INF_INT;
    int dead_before_peak_pulls = 0;
    int max_span_ext = 0;
    int bp_score = 0;
    bool from_bal_r2r2 = false;
    std::vector<RepairStep> steps;
};

static void score_steps_register_pressure(const DagPressureProfile& press, int n_sv,
                                          int anchor_step,
                                          const std::unordered_set<i64>& base_vals,
                                          const std::vector<RepairStep>& steps,
                                          int& dead_pulls_out, int& max_span_out) {
    dead_pulls_out = 0;
    max_span_out = 0;
    if (!press.valid || press.pos_of.empty() || anchor_step < 0) return;

    std::unordered_set<i64> checked;
    auto check_val = [&](i64 v) {
        if (!base_vals.count(v) || !checked.insert(v).second) return;
        auto it = press.val_to_node.find(v);
        if (it == press.val_to_node.end()) return;
        int w = it->second;
        if (w < n_sv || w >= static_cast<int>(press.last_use.size())) return;
        int lu = press.last_use[w];
        if (lu < 0) lu = press.pos_of[w];
        if (lu >= 0 && anchor_step > lu) {
            int ext = anchor_step - lu;
            if (ext > max_span_out) max_span_out = ext;
            if (press.peak_lo >= 0 && lu < press.peak_lo && anchor_step >= press.peak_lo) {
                ++dead_pulls_out;
            }
        }
    };
    for (const auto& st : steps) {
        check_val(st.a);
        check_val(st.b);
    }
}

// Extract compact deduplicated R_2_probe slice (<= 16,384 entries) prioritizing:
//   - smallest max_operand_step, smallest |val|, diverse parent pairs, and bit-length spread
// Returned indices are sorted by ws.vals[idx] for fast galloping two-pointer scans!
static std::vector<uint32_t> extract_r2_probe_slice(const SharedGbWorkspace& ws,
                                                    const Engine1Context& e1,
                                                    i64 max_target,
                                                    size_t limit = 16384ULL) {
    std::vector<uint32_t> out;
    const size_t N2 = ws.table_size;
    if (N2 == 0) return out;
    if (N2 <= limit) {
        out.resize(N2);
        std::iota(out.begin(), out.end(), 0U);
        return out;
    }

    const uint64_t* S = ws.vals.data();
    const uint32_t* R2 = ws.recipes.data();
    std::vector<uint8_t> picked(N2, 0);
    out.reserve(limit);

    auto parent_sig = [&](uint32_t rec) -> u64 {
        uint32_t r1i = rec & 0xFFFFFU;
        uint32_t r1rec = e1.r1_recipes[r1i];
        uint32_t u = r1rec & 0xFFU;
        uint32_t v = (r1rec >> 8) & 0xFFU;
        uint32_t vi = (rec >> 20) & 0xFFU;
        return (static_cast<u64>(u) << 16) | (static_cast<u64>(v) << 8) | static_cast<u64>(vi);
    };

    // Quota 1 (4,096): smallest |val| (includes all r2p <= 32 for exact T * r2p div probes!)
    const size_t q_small = std::min<size_t>(4096ULL, limit / 4ULL);
    std::unordered_map<u64, uint16_t> sig_cnt;
    sig_cnt.reserve(limit * 2);
    for (size_t i = 0; i < N2 && out.size() < q_small; ++i) {
        if (S[i] <= 64ULL || sig_cnt[parent_sig(R2[i])] < 4U) {
            picked[i] = 1;
            out.push_back(static_cast<uint32_t>(i));
            ++sig_cnt[parent_sig(R2[i])];
        }
    }

    // Quota 2 (6,144): smallest max_operand_step globally with diverse parent pairs
    const size_t q_early_target = out.size() + std::min<size_t>(6144ULL, (limit * 3ULL) / 8ULL);
    const size_t sample_n = std::min<size_t>(N2, 196608ULL);
    struct StepCand { uint16_t ms; uint8_t bl; uint32_t idx; };
    std::vector<StepCand> scands;
    scands.reserve(sample_n);
    for (size_t k = 0; k < sample_n; ++k) {
        size_t idx = (k * N2) / sample_n;
        if (picked[idx]) continue;
        scands.push_back(StepCand{e1.r2_max_step(R2[idx]),
                                  static_cast<uint8_t>(bitlen64(static_cast<i64>(S[idx]))),
                                  static_cast<uint32_t>(idx)});
    }
    const size_t need_early = std::min(scands.size(), (q_early_target - out.size()) * 3ULL);
    if (need_early < scands.size()) {
        std::nth_element(scands.begin(), scands.begin() + need_early, scands.end(),
                         [](const StepCand& a, const StepCand& b) {
                             if (a.ms != b.ms) return a.ms < b.ms;
                             if (a.bl != b.bl) return a.bl < b.bl;
                             return a.idx < b.idx;
                         });
        scands.resize(need_early);
    }
    std::sort(scands.begin(), scands.end(), [](const StepCand& a, const StepCand& b) {
        if (a.ms != b.ms) return a.ms < b.ms;
        if (a.bl != b.bl) return a.bl < b.bl;
        return a.idx < b.idx;
    });
    for (const auto& sc : scands) {
        if (out.size() >= q_early_target) break;
        u64 ps = parent_sig(R2[sc.idx]);
        if (sig_cnt[ps] < 3U) {
            picked[sc.idx] = 1;
            out.push_back(sc.idx);
            ++sig_cnt[ps];
        }
    }

    // Quota 3 (remaining up to limit): stratified bit-length coverage (emphasizing half-bitlen & top-bitlen)
    const int max_bl = std::max(8, bitlen64(max_target));
    const int half_bl = (max_bl + 1) / 2;
    size_t rem_slots = (limit > out.size()) ? (limit - out.size()) : 0ULL;
    if (rem_slots > 0) {
        // Focus half of remaining slots near half_bl (R2 * R2) and half across full S
        size_t half_lo = static_cast<size_t>(
            std::lower_bound(S, S + N2, (half_bl > 6) ? (1ULL << (half_bl - 6)) : 2ULL) - S);
        size_t half_hi = static_cast<size_t>(
            std::upper_bound(S, S + N2, (half_bl + 5 < 62) ? (1ULL << (half_bl + 5)) : ~0ULL) - S);
        const size_t half_slots = (half_hi > half_lo + 64) ? (rem_slots / 2ULL) : 0ULL;
        if (half_slots > 0) {
            size_t span = half_hi - half_lo;
            for (size_t k = 0; k < half_slots && out.size() < limit; ++k) {
                size_t win_lo = half_lo + (k * span) / half_slots;
                size_t win_hi = std::min(half_hi, win_lo + std::max<size_t>(1ULL, std::min<size_t>(16ULL, span / half_slots)));
                uint32_t best_i = static_cast<uint32_t>(win_lo);
                uint16_t best_ms = 65535U;
                bool found = false;
                for (size_t p = win_lo; p < win_hi; ++p) {
                    if (picked[p]) continue;
                    uint16_t ms = e1.r2_max_step(R2[p]);
                    if (!found || ms < best_ms) { best_ms = ms; best_i = static_cast<uint32_t>(p); found = true; }
                }
                if (found) { picked[best_i] = 1; out.push_back(best_i); }
            }
        }
        size_t rem2 = (limit > out.size()) ? (limit - out.size()) : 0ULL;
        if (rem2 > 0) {
            for (size_t k = 0; k < rem2 && out.size() < limit; ++k) {
                size_t win_lo = (k * N2) / rem2;
                size_t win_hi = std::min(N2, win_lo + std::max<size_t>(1ULL, std::min<size_t>(16ULL, N2 / rem2)));
                uint32_t best_i = static_cast<uint32_t>(win_lo);
                uint16_t best_ms = 65535U;
                bool found = false;
                for (size_t p = win_lo; p < win_hi; ++p) {
                    if (picked[p]) continue;
                    uint16_t ms = e1.r2_max_step(R2[p]);
                    if (!found || ms < best_ms) { best_ms = ms; best_i = static_cast<uint32_t>(p); found = true; }
                }
                if (found) { picked[best_i] = 1; out.push_back(best_i); }
            }
        }
    }

    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

static void insert_core_cand(std::vector<CoreRankedCand>& cands, int budget,
                             const DagPressureProfile& press, int n_sv, int anchor_step,
                             const std::unordered_set<i64>& base_vals,
                             const Engine1Context& e1,
                             int cost, bool from_bal,
                             std::vector<RepairStep>&& steps) {
    if (cost > budget || steps.empty()) return;
    // Deduplicate by sorted step output values + ops
    for (const auto& ex : cands) {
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
    int dp = 0, mspan = 0;
    score_steps_register_pressure(press, n_sv, anchor_step, base_vals, steps, dp, mspan);
    int bp = e1.chain_bp_score(steps);
    cands.push_back(CoreRankedCand{cost, dp, mspan, bp, from_bal, std::move(steps)});
    static constexpr size_t MAX_KEEP_CONE = 12;
    if (cands.size() > MAX_KEEP_CONE) {
        std::sort(cands.begin(), cands.end(), [](const CoreRankedCand& a, const CoreRankedCand& b) {
            if (a.cost != b.cost) return a.cost < b.cost;
            if (a.dead_before_peak_pulls != b.dead_before_peak_pulls) return a.dead_before_peak_pulls < b.dead_before_peak_pulls;
            if (a.max_span_ext != b.max_span_ext) return a.max_span_ext < b.max_span_ext;
            return a.bp_score < b.bp_score;
        });
        cands.resize(MAX_KEEP_CONE);
    }
}

// Balanced (2+2) 5-Op MITM Probe: R_2_probe op R_2 == T
// Probes: T - r2p, T + r2p, r2p - T, exact T / r2p (r2p >= 2 && T % r2p == 0),
//         exact T * r2p (2 <= r2p <= 32 && T * r2p <= vl), and r2p / T (r2p % T == 0 && r2p/T <= 32).
static void probe_bal_r2r2_against_r2(i64 T, i64 vl,
                                      const SharedGbWorkspace& ws,
                                      const Engine1Context& e1,
                                      const std::vector<uint32_t>& r2_probe_idx,
                                      const NodeBitset384* forb,
                                      const std::unordered_set<i64>& base_vals,
                                      const DagPressureProfile& press, int n_sv, int anchor_step,
                                      int budget,
                                      std::chrono::steady_clock::time_point deadline,
                                      std::vector<CoreRankedCand>& out_cands) {
    const size_t N2 = ws.table_size;
    const size_t NP = r2_probe_idx.size();
    if (N2 == 0 || NP == 0 || budget < 4) return;

    const uint64_t* S = ws.vals.data();
    const uint32_t* R2 = ws.recipes.data();
    const i128 vl128 = static_cast<i128>(vl);
    const uint64_t uT = static_cast<uint64_t>(T);

    // Filter r2_probe_idx once for this target/cone using O(1) forbidden mask
    std::vector<uint32_t> safe_p;
    safe_p.reserve(NP);
    for (uint32_t idx : r2_probe_idx) {
        if (!forb || e1.r2_ok(R2[idx], *forb)) safe_p.push_back(idx);
    }
    const size_t NS = safe_p.size();
    if (NS == 0) return;

    std::vector<RepairStep> raw;
    raw.reserve(8);
    int hits = 0;
    static constexpr int MAX_BAL_HITS = 8;

    auto record_pair = [&](uint32_t ia, uint32_t ib, uint8_t op, bool a_first) {
        if (forb && !e1.r2_ok(R2[ib], *forb)) return;
        raw.clear();
        e1.emit_r2(S[ia], R2[ia], raw);
        if (ib != ia) e1.emit_r2(S[ib], R2[ib], raw);
        i64 lhs = a_first ? static_cast<i64>(S[ia]) : static_cast<i64>(S[ib]);
        i64 rhs = a_first ? static_cast<i64>(S[ib]) : static_cast<i64>(S[ia]);
        raw.push_back(RepairStep{T, lhs, rhs, op});
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(base_vals, T, vl, raw, clean);
        if (c <= budget) {
            insert_core_cand(out_cands, budget, press, n_sv, anchor_step, base_vals, e1,
                             c, true, std::move(clean));
            ++hits;
        }
    };

    // 1) T - r2p (OP_ADD: r2p + r2 == T) — galloping two-pointer (safe_p asc, j desc)
    {
        size_t j = static_cast<size_t>(std::upper_bound(S, S + N2, uT) - S);
        if (j >= N2) j = N2 - 1;
        for (size_t k = 0; k < NS && hits < MAX_BAL_HITS; ++k) {
            if ((k & 4095ULL) == 0 && std::chrono::steady_clock::now() >= deadline) return;
            uint32_t pi = safe_p[k];
            uint64_t r2p = S[pi];
            if (r2p >= uT) break;
            uint64_t want = uT - r2p;
            if (j >= 1024 && S[j - 1024] > want) {
                j = static_cast<size_t>(std::upper_bound(S, S + j + 1, want) - S);
                if (j > 0) --j;
            } else {
                while (j > 0 && S[j] > want) --j;
            }
            if (S[j] == want) record_pair(pi, static_cast<uint32_t>(j), OP_ADD, true);
        }
    }

    // 2) T + r2p (OP_SUB: r2 - r2p == T) — galloping two-pointer (safe_p asc, j asc)
    {
        size_t j = static_cast<size_t>(std::lower_bound(S, S + N2, uT + S[safe_p[0]]) - S);
        for (size_t k = 0; k < NS && j < N2 && hits < MAX_BAL_HITS; ++k) {
            if ((k & 4095ULL) == 0 && std::chrono::steady_clock::now() >= deadline) return;
            uint32_t pi = safe_p[k];
            i128 want128 = static_cast<i128>(T) + static_cast<i128>(S[pi]);
            if (want128 > vl128) break;
            uint64_t want = static_cast<uint64_t>(want128);
            if (j + 1024 < N2 && S[j + 1024] < want) {
                j = static_cast<size_t>(std::lower_bound(S + j, S + N2, want) - S);
            } else {
                while (j < N2 && S[j] < want) ++j;
            }
            if (j < N2 && S[j] == want) record_pair(pi, static_cast<uint32_t>(j), OP_SUB, false);
        }
    }

    // 3) r2p - T (OP_SUB: r2p - r2 == T) — galloping two-pointer (safe_p > T asc, j asc)
    {
        size_t k0 = 0;
        {
            // binary search first k with S[safe_p[k]] > uT
            size_t lo = 0, hi = NS;
            while (lo < hi) {
                size_t mid = lo + ((hi - lo) >> 1);
                if (S[safe_p[mid]] <= uT) lo = mid + 1;
                else hi = mid;
            }
            k0 = lo;
        }
        size_t j = 0;
        for (size_t k = k0; k < NS && j < N2 && hits < MAX_BAL_HITS; ++k) {
            if ((k & 4095ULL) == 0 && std::chrono::steady_clock::now() >= deadline) return;
            uint32_t pi = safe_p[k];
            uint64_t want = S[pi] - uT;
            if (j + 1024 < N2 && S[j + 1024] < want) {
                j = static_cast<size_t>(std::lower_bound(S + j, S + N2, want) - S);
            } else {
                while (j < N2 && S[j] < want) ++j;
            }
            if (j < N2 && S[j] == want) record_pair(pi, static_cast<uint32_t>(j), OP_SUB, true);
        }
    }

    // 4) exact T / r2p (OP_MUL: r2p * r2 == T, r2p >= 2 && T % r2p == 0)
    //    AND exact T * r2p (OP_DIV: r2 / r2p == T, 2 <= r2p <= 32 && T * r2p <= vl)
    for (size_t k = 0; k < NS && hits < MAX_BAL_HITS; ++k) {
        if ((k & 4095ULL) == 0 && std::chrono::steady_clock::now() >= deadline) return;
        uint32_t pi = safe_p[k];
        uint64_t r2p = S[pi];
        if (r2p < 2ULL) continue;
        if (r2p <= 32ULL) {
            i128 prod = static_cast<i128>(T) * static_cast<i128>(r2p);
            if (prod <= vl128) {
                uint64_t want = static_cast<uint64_t>(prod);
                const uint64_t* it = std::lower_bound(S, S + N2, want);
                if (it != S + N2 && *it == want) {
                    record_pair(pi, static_cast<uint32_t>(it - S), OP_DIV, false);
                }
            }
        }
        if (r2p < uT && (uT % r2p) == 0ULL) {
            uint64_t q = uT / r2p;
            const uint64_t* it = std::lower_bound(S, S + N2, q);
            if (it != S + N2 && *it == q) {
                record_pair(pi, static_cast<uint32_t>(it - S), OP_MUL, true);
            }
        } else if (r2p > uT && (r2p % uT) == 0ULL) {
            uint64_t q = r2p / uT;
            if (q >= 2ULL && q <= 32ULL) {
                const uint64_t* it = std::lower_bound(S, S + N2, q);
                if (it != S + N2 && *it == q) {
                    record_pair(pi, static_cast<uint32_t>(it - S), OP_DIV, true);
                }
            }
        }
    }
}

// Probe a single internal 1-exit shared-core cone u against the ALREADY-BUILT shared R_1/R_2/E1_R3 tables!
// Enforces exact O(1) forbidden_mask[u] validation on every leaf operand.
static void probe_core_1exit_single_cone(const Puzzle& p,
                                         const std::vector<DagNode>& dag,
                                         const PostDomCone& cone,
                                         const DagPressureProfile& press,
                                         const SharedGbWorkspace& ws,
                                         const Engine1Context& e1,
                                         const std::vector<uint32_t>& r2_probe_idx,
                                         bool enable_bal_r2r2,
                                         std::chrono::steady_clock::time_point deadline,
                                         std::vector<CoreRankedCand>& out_cands) {
    out_cands.clear();
    const i64 T = static_cast<i64>(dag[cone.u].val);
    const i64 vl = p.value_limit;
    const i128 vl128 = static_cast<i128>(vl);
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int budget = cone.dom_gain;  // catches BOTH strict (< dom_gain) AND neutral (== dom_gain)!
    const int anchor_step = (press.valid && cone.u < static_cast<int>(press.pos_of.size()))
                                ? press.pos_of[cone.u]
                                : -1;

    const size_t N1 = e1.r1_vals.size();
    const uint64_t* S1 = e1.r1_vals.data();
    const size_t N2 = ws.table_size;
    const uint64_t* S2 = ws.vals.data();
    const uint32_t* R2 = ws.recipes.data();
    const size_t N3 = ws.r4_size;
    const uint64_t* S3 = ws.r4_vals.data();

    // Collect all safe V values directly from cone.v_safe_ids (100% coverage of V_non_desc(u)!)
    std::vector<i64> v_safe;
    v_safe.reserve(cone.v_safe_ids.size());
    for (int w : cone.v_safe_ids) v_safe.push_back(static_cast<i64>(dag[w].val));
    std::sort(v_safe.begin(), v_safe.end());
    v_safe.erase(std::unique(v_safe.begin(), v_safe.end()), v_safe.end());

    std::vector<RepairStep> raw;
    raw.reserve(10);
    auto commit = [&](bool from_bal) {
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(cone.v_safe_vals, T, vl, raw, clean);
        if (c > 0 && c <= budget) {
            insert_core_cand(out_cands, budget, press, n_sv, anchor_step, cone.v_safe_vals,
                             e1, c, from_bal, std::move(clean));
        }
    };

    auto lookup_safe_r1 = [&](uint64_t want, uint32_t& r1i_out) -> bool {
        if (N1 == 0) return false;
        const uint64_t* it = std::lower_bound(S1, S1 + N1, want);
        if (it == S1 + N1 || *it != want) return false;
        uint32_t idx = static_cast<uint32_t>(it - S1);
        if (!e1.r1_ok(idx, cone.forbidden_mask)) return false;
        r1i_out = idx;
        return true;
    };

    auto lookup_safe_r2 = [&](uint64_t want, uint32_t& r2rec_out) -> bool {
        if (N2 == 0) return false;
        const uint64_t* it = std::lower_bound(S2, S2 + N2, want);
        if (it == S2 + N2 || *it != want) return false;
        uint32_t rec = R2[static_cast<size_t>(it - S2)];
        if (!e1.r2_ok(rec, cone.forbidden_mask)) return false;
        r2rec_out = rec;
        return true;
    };

    auto lookup_safe_r3 = [&](uint64_t want, size_t& idx3_out) -> bool {
        if (N3 == 0) return false;
        const uint64_t* it = std::lower_bound(S3, S3 + N3, want);
        if (it == S3 + N3 || *it != want) return false;
        size_t idx = static_cast<size_t>(it - S3);
        if (!e1.e1_r3_ok(ws, idx, cone.forbidden_mask)) return false;
        idx3_out = idx;
        return true;
    };

    // 1. cost == 1: V_safe op V_safe
    for (i64 v : v_safe) {
        if (T > v && cone.v_safe_vals.count(T - v)) {
            raw = {RepairStep{T, T - v, v, OP_ADD}}; commit(false);
        }
        if (static_cast<i128>(T) + v <= vl128 && cone.v_safe_vals.count(T + v)) {
            raw = {RepairStep{T, T + v, v, OP_SUB}}; commit(false);
        }
        if (v > T && cone.v_safe_vals.count(v - T)) {
            raw = {RepairStep{T, v, v - T, OP_SUB}}; commit(false);
        }
        if (v > 1 && (T % v) == 0 && cone.v_safe_vals.count(T / v)) {
            raw = {RepairStep{T, T / v, v, OP_MUL}}; commit(false);
        }
        if (v > 1 && static_cast<i128>(T) * v <= vl128 && cone.v_safe_vals.count(T * v)) {
            raw = {RepairStep{T, T * v, v, OP_DIV}}; commit(false);
        }
    }

    // 2. cost == 2: direct T in R_2, and R_1 op V_safe
    {
        uint32_t r2rec = 0;
        if (lookup_safe_r2(static_cast<uint64_t>(T), r2rec)) {
            raw.clear(); e1.emit_r2(static_cast<uint64_t>(T), r2rec, raw); commit(false);
        }
        uint32_t r1i = 0;
        for (i64 v : v_safe) {
            if (T > v && lookup_safe_r1(static_cast<uint64_t>(T - v), r1i)) {
                raw.clear(); e1.emit_r1(r1i, raw);
                raw.push_back(RepairStep{T, T - v, v, OP_ADD}); commit(false);
            }
            if (static_cast<i128>(T) + v <= vl128 && lookup_safe_r1(static_cast<uint64_t>(T + v), r1i)) {
                raw.clear(); e1.emit_r1(r1i, raw);
                raw.push_back(RepairStep{T, T + v, v, OP_SUB}); commit(false);
            }
            if (v > T && lookup_safe_r1(static_cast<uint64_t>(v - T), r1i)) {
                raw.clear(); e1.emit_r1(r1i, raw);
                raw.push_back(RepairStep{T, v, v - T, OP_SUB}); commit(false);
            }
            if (v > 1 && (T % v) == 0 && lookup_safe_r1(static_cast<uint64_t>(T / v), r1i)) {
                raw.clear(); e1.emit_r1(r1i, raw);
                raw.push_back(RepairStep{T, T / v, v, OP_MUL}); commit(false);
            }
            if (v > 1 && static_cast<i128>(T) * v <= vl128 && lookup_safe_r1(static_cast<uint64_t>(T * v), r1i)) {
                raw.clear(); e1.emit_r1(r1i, raw);
                raw.push_back(RepairStep{T, T * v, v, OP_DIV}); commit(false);
            }
            if (v > T && (v % T) == 0 && lookup_safe_r1(static_cast<uint64_t>(v / T), r1i)) {
                raw.clear(); e1.emit_r1(r1i, raw);
                raw.push_back(RepairStep{T, v, v / T, OP_DIV}); commit(false);
            }
        }
    }

    if (std::chrono::steady_clock::now() >= deadline) return;

    // 3. cost == 3: direct T in E1_R3, R_2 op V_safe, and R_1 op R_1
    if (budget >= 3) {
        size_t idx3 = 0;
        if (lookup_safe_r3(static_cast<uint64_t>(T), idx3)) {
            raw.clear();
            if (e1.emit_e1_r3(ws, idx3, vl, raw)) commit(false);
        }
        uint32_t r2rec = 0;
        for (i64 v : v_safe) {
            if (T > v && lookup_safe_r2(static_cast<uint64_t>(T - v), r2rec)) {
                raw.clear(); e1.emit_r2(static_cast<uint64_t>(T - v), r2rec, raw);
                raw.push_back(RepairStep{T, T - v, v, OP_ADD}); commit(false);
            }
            if (static_cast<i128>(T) + v <= vl128 && lookup_safe_r2(static_cast<uint64_t>(T + v), r2rec)) {
                raw.clear(); e1.emit_r2(static_cast<uint64_t>(T + v), r2rec, raw);
                raw.push_back(RepairStep{T, T + v, v, OP_SUB}); commit(false);
            }
            if (v > T && lookup_safe_r2(static_cast<uint64_t>(v - T), r2rec)) {
                raw.clear(); e1.emit_r2(static_cast<uint64_t>(v - T), r2rec, raw);
                raw.push_back(RepairStep{T, v, v - T, OP_SUB}); commit(false);
            }
            if (v > 1 && (T % v) == 0 && lookup_safe_r2(static_cast<uint64_t>(T / v), r2rec)) {
                raw.clear(); e1.emit_r2(static_cast<uint64_t>(T / v), r2rec, raw);
                raw.push_back(RepairStep{T, T / v, v, OP_MUL}); commit(false);
            }
            if (v > 1 && static_cast<i128>(T) * v <= vl128 && lookup_safe_r2(static_cast<uint64_t>(T * v), r2rec)) {
                raw.clear(); e1.emit_r2(static_cast<uint64_t>(T * v), r2rec, raw);
                raw.push_back(RepairStep{T, T * v, v, OP_DIV}); commit(false);
            }
            if (v > T && (v % T) == 0 && lookup_safe_r2(static_cast<uint64_t>(v / T), r2rec)) {
                raw.clear(); e1.emit_r2(static_cast<uint64_t>(v / T), r2rec, raw);
                raw.push_back(RepairStep{T, v, v / T, OP_DIV}); commit(false);
            }
        }
    }

    // Collect valid safe R_1 indices once for R_1 op R_1, R_2 op R_1, and E1_R3 op R_1!
    std::vector<uint32_t> safe_r1;
    if (N1 > 0 && budget >= 3) {
        safe_r1.reserve(N1);
        for (size_t i = 0; i < N1; ++i) {
            if (e1.r1_ok(static_cast<uint32_t>(i), cone.forbidden_mask)) {
                safe_r1.push_back(static_cast<uint32_t>(i));
            }
        }
    }
    const size_t NR1S = safe_r1.size();

    // R_1 op R_1 (cost == 3)
    if (NR1S > 0 && budget >= 3) {
        const uint64_t uT = static_cast<uint64_t>(T);
        const uint64_t rt = static_cast<uint64_t>(exact_isqrt(T));
        // MUL
        size_t j = NR1S - 1;
        for (size_t i = 0; i < NR1S; ++i) {
            uint64_t a = S1[safe_r1[i]];
            if (a > rt) break;
            if (a < 2ULL || (uT % a) != 0ULL) continue;
            uint64_t q = uT / a;
            while (j > i && S1[safe_r1[j]] > q) --j;
            if (S1[safe_r1[j]] == q) {
                raw.clear();
                e1.emit_r1(safe_r1[i], raw);
                if (j != i) e1.emit_r1(safe_r1[j], raw);
                raw.push_back(RepairStep{T, static_cast<i64>(a), static_cast<i64>(q), OP_MUL});
                commit(false);
            }
        }
        // ADD
        j = NR1S - 1;
        for (size_t i = 0; i < NR1S; ++i) {
            uint64_t a = S1[safe_r1[i]];
            if (a > uT / 2ULL) break;
            uint64_t want = uT - a;
            while (j > i && S1[safe_r1[j]] > want) --j;
            if (S1[safe_r1[j]] == want) {
                raw.clear();
                e1.emit_r1(safe_r1[i], raw);
                if (j != i) e1.emit_r1(safe_r1[j], raw);
                raw.push_back(RepairStep{T, static_cast<i64>(a), static_cast<i64>(want), OP_ADD});
                commit(false);
            }
        }
        // SUB (S1[j] - S1[i] == T)
        j = 0;
        for (size_t i = 0; i < NR1S; ++i) {
            i128 want128 = static_cast<i128>(S1[safe_r1[i]]) + T;
            if (want128 > vl128) break;
            uint64_t want = static_cast<uint64_t>(want128);
            while (j < NR1S && S1[safe_r1[j]] < want) ++j;
            if (j < NR1S && S1[safe_r1[j]] == want) {
                raw.clear();
                e1.emit_r1(safe_r1[j], raw);
                e1.emit_r1(safe_r1[i], raw);
                raw.push_back(RepairStep{T, static_cast<i64>(want), static_cast<i64>(S1[safe_r1[i]]), OP_SUB});
                commit(false);
            }
        }
    }

    if (std::chrono::steady_clock::now() >= deadline) return;

    // 4. cost == 4: E1_R3 op V_safe, and R_2 op R_1
    if (budget >= 4) {
        // E1_R3 op V_safe
        if (N3 > 0) {
            size_t idx3 = 0;
            for (i64 v : v_safe) {
                if (T > v && lookup_safe_r3(static_cast<uint64_t>(T - v), idx3)) {
                    raw.clear();
                    if (e1.emit_e1_r3(ws, idx3, vl, raw)) { raw.push_back(RepairStep{T, T - v, v, OP_ADD}); commit(false); }
                }
                if (static_cast<i128>(T) + v <= vl128 && lookup_safe_r3(static_cast<uint64_t>(T + v), idx3)) {
                    raw.clear();
                    if (e1.emit_e1_r3(ws, idx3, vl, raw)) { raw.push_back(RepairStep{T, T + v, v, OP_SUB}); commit(false); }
                }
                if (v > T && lookup_safe_r3(static_cast<uint64_t>(v - T), idx3)) {
                    raw.clear();
                    if (e1.emit_e1_r3(ws, idx3, vl, raw)) { raw.push_back(RepairStep{T, v, v - T, OP_SUB}); commit(false); }
                }
                if (v > 1 && (T % v) == 0 && lookup_safe_r3(static_cast<uint64_t>(T / v), idx3)) {
                    raw.clear();
                    if (e1.emit_e1_r3(ws, idx3, vl, raw)) { raw.push_back(RepairStep{T, T / v, v, OP_MUL}); commit(false); }
                }
                if (v > 1 && static_cast<i128>(T) * v <= vl128 && lookup_safe_r3(static_cast<uint64_t>(T * v), idx3)) {
                    raw.clear();
                    if (e1.emit_e1_r3(ws, idx3, vl, raw)) { raw.push_back(RepairStep{T, T * v, v, OP_DIV}); commit(false); }
                }
            }
        }

        // R_2 op R_1 (galloping two-pointer over safe_r1 and S2!)
        if (N2 > 0 && NR1S > 0) {
            const uint64_t uT = static_cast<uint64_t>(T);
            int r2r1_hits = 0;
            static constexpr int MAX_R2R1_HITS = 10;
            auto try_r2r1 = [&](size_t j2, uint32_t r1i, uint8_t op, bool r2_first) {
                if (!e1.r2_ok(R2[j2], cone.forbidden_mask)) return;
                raw.clear();
                e1.emit_r2(S2[j2], R2[j2], raw);
                e1.emit_r1(r1i, raw);
                i64 a = r2_first ? static_cast<i64>(S2[j2]) : static_cast<i64>(S1[r1i]);
                i64 b = r2_first ? static_cast<i64>(S1[r1i]) : static_cast<i64>(S2[j2]);
                raw.push_back(RepairStep{T, a, b, op});
                commit(false);
                ++r2r1_hits;
            };
            // MUL: S2[j] * S1[r1i] == T
            size_t j = N2 - 1;
            for (size_t i = 0; i < NR1S && r2r1_hits < MAX_R2R1_HITS; ++i) {
                if ((i & 8191ULL) == 0 && std::chrono::steady_clock::now() >= deadline) return;
                uint32_t r1i = safe_r1[i];
                uint64_t r1v = S1[r1i];
                if (r1v < 2ULL) continue;
                if (r1v > uT) break;
                if ((uT % r1v) != 0ULL) continue;
                uint64_t q = uT / r1v;
                if (j >= 1024 && S2[j - 1024] > q) {
                    j = static_cast<size_t>(std::upper_bound(S2, S2 + j + 1, q) - S2);
                    if (j > 0) --j;
                } else { while (j > 0 && S2[j] > q) --j; }
                if (S2[j] == q) try_r2r1(j, r1i, OP_MUL, true);
            }
            // ADD: S2[j] + S1[r1i] == T
            j = static_cast<size_t>(std::upper_bound(S2, S2 + N2, uT) - S2);
            if (j >= N2) j = N2 - 1;
            for (size_t i = 0; i < NR1S && r2r1_hits < MAX_R2R1_HITS; ++i) {
                if ((i & 8191ULL) == 0 && std::chrono::steady_clock::now() >= deadline) return;
                uint32_t r1i = safe_r1[i];
                uint64_t r1v = S1[r1i];
                if (r1v >= uT) break;
                uint64_t want = uT - r1v;
                if (j >= 1024 && S2[j - 1024] > want) {
                    j = static_cast<size_t>(std::upper_bound(S2, S2 + j + 1, want) - S2);
                    if (j > 0) --j;
                } else { while (j > 0 && S2[j] > want) --j; }
                if (S2[j] == want) try_r2r1(j, r1i, OP_ADD, true);
            }
            // SUB: S2[j] - S1[r1i] == T
            j = 0;
            for (size_t i = 0; i < NR1S && j < N2 && r2r1_hits < MAX_R2R1_HITS; ++i) {
                if ((i & 8191ULL) == 0 && std::chrono::steady_clock::now() >= deadline) return;
                uint32_t r1i = safe_r1[i];
                i128 want128 = static_cast<i128>(T) + static_cast<i128>(S1[r1i]);
                if (want128 > vl128) break;
                uint64_t want = static_cast<uint64_t>(want128);
                if (j + 1024 < N2 && S2[j + 1024] < want) {
                    j = static_cast<size_t>(std::lower_bound(S2 + j, S2 + N2, want) - S2);
                } else { while (j < N2 && S2[j] < want) ++j; }
                if (j < N2 && S2[j] == want) try_r2r1(j, r1i, OP_SUB, true);
            }
            // REV-SUB: S1[r1i] - S2[j] == T
            j = 0;
            for (size_t i = 0; i < NR1S && j < N2 && r2r1_hits < MAX_R2R1_HITS; ++i) {
                if ((i & 8191ULL) == 0 && std::chrono::steady_clock::now() >= deadline) return;
                uint32_t r1i = safe_r1[i];
                uint64_t r1v = S1[r1i];
                if (r1v <= uT) continue;
                uint64_t want = r1v - uT;
                if (j + 1024 < N2 && S2[j + 1024] < want) {
                    j = static_cast<size_t>(std::lower_bound(S2 + j, S2 + N2, want) - S2);
                } else { while (j < N2 && S2[j] < want) ++j; }
                if (j < N2 && S2[j] == want) try_r2r1(j, r1i, OP_SUB, false);
            }
            // DIV: S2[j] / S1[r1i] == T (for small r1v <= 64)
            for (size_t i = 0; i < NR1S && r2r1_hits < MAX_R2R1_HITS; ++i) {
                uint32_t r1i = safe_r1[i];
                uint64_t r1v = S1[r1i];
                if (r1v < 2ULL) continue;
                if (r1v > 64ULL) break;
                i128 prod = static_cast<i128>(T) * static_cast<i128>(r1v);
                if (prod > vl128) break;
                uint64_t want = static_cast<uint64_t>(prod);
                const uint64_t* it = std::lower_bound(S2, S2 + N2, want);
                if (it != S2 + N2 && *it == want) {
                    try_r2r1(static_cast<size_t>(it - S2), r1i, OP_DIV, true);
                }
            }
        }
    }

    if (std::chrono::steady_clock::now() >= deadline) return;

    // 5. cost == 5: E1_R3 op R_1 + Balanced (2+2) R_2_probe op R_2!
    if (budget >= 5) {
        // E1_R3 op R_1
        if (N3 > 0 && NR1S > 0) {
            const uint64_t uT = static_cast<uint64_t>(T);
            int r3r1_hits = 0;
            static constexpr int MAX_R3R1_HITS = 8;
            auto try_r3r1 = [&](size_t j3, uint32_t r1i, uint8_t op, bool r3_first) {
                if (!e1.e1_r3_ok(ws, j3, cone.forbidden_mask)) return;
                raw.clear();
                if (!e1.emit_e1_r3(ws, j3, vl, raw)) return;
                e1.emit_r1(r1i, raw);
                i64 a = r3_first ? static_cast<i64>(S3[j3]) : static_cast<i64>(S1[r1i]);
                i64 b = r3_first ? static_cast<i64>(S1[r1i]) : static_cast<i64>(S3[j3]);
                raw.push_back(RepairStep{T, a, b, op});
                commit(false);
                ++r3r1_hits;
            };
            size_t j = N3 - 1;
            for (size_t i = 0; i < NR1S && r3r1_hits < MAX_R3R1_HITS; ++i) {
                if ((i & 8191ULL) == 0 && std::chrono::steady_clock::now() >= deadline) return;
                uint32_t r1i = safe_r1[i];
                uint64_t r1v = S1[r1i];
                if (r1v < 2ULL) continue;
                if (r1v > uT) break;
                if ((uT % r1v) != 0ULL) continue;
                uint64_t q = uT / r1v;
                if (j >= 1024 && S3[j - 1024] > q) {
                    j = static_cast<size_t>(std::upper_bound(S3, S3 + j + 1, q) - S3);
                    if (j > 0) --j;
                } else { while (j > 0 && S3[j] > q) --j; }
                if (S3[j] == q) try_r3r1(j, r1i, OP_MUL, true);
            }
            j = static_cast<size_t>(std::upper_bound(S3, S3 + N3, uT) - S3);
            if (j >= N3) j = N3 - 1;
            for (size_t i = 0; i < NR1S && r3r1_hits < MAX_R3R1_HITS; ++i) {
                if ((i & 8191ULL) == 0 && std::chrono::steady_clock::now() >= deadline) return;
                uint32_t r1i = safe_r1[i];
                uint64_t r1v = S1[r1i];
                if (r1v >= uT) break;
                uint64_t want = uT - r1v;
                if (j >= 1024 && S3[j - 1024] > want) {
                    j = static_cast<size_t>(std::upper_bound(S3, S3 + j + 1, want) - S3);
                    if (j > 0) --j;
                } else { while (j > 0 && S3[j] > want) --j; }
                if (S3[j] == want) try_r3r1(j, r1i, OP_ADD, true);
            }
            j = 0;
            for (size_t i = 0; i < NR1S && j < N3 && r3r1_hits < MAX_R3R1_HITS; ++i) {
                if ((i & 8191ULL) == 0 && std::chrono::steady_clock::now() >= deadline) return;
                uint32_t r1i = safe_r1[i];
                i128 want128 = static_cast<i128>(T) + static_cast<i128>(S1[r1i]);
                if (want128 > vl128) break;
                uint64_t want = static_cast<uint64_t>(want128);
                if (j + 1024 < N3 && S3[j + 1024] < want) {
                    j = static_cast<size_t>(std::lower_bound(S3 + j, S3 + N3, want) - S3);
                } else { while (j < N3 && S3[j] < want) ++j; }
                if (j < N3 && S3[j] == want) try_r3r1(j, r1i, OP_SUB, true);
            }
            j = 0;
            for (size_t i = 0; i < NR1S && j < N3 && r3r1_hits < MAX_R3R1_HITS; ++i) {
                if ((i & 8191ULL) == 0 && std::chrono::steady_clock::now() >= deadline) return;
                uint32_t r1i = safe_r1[i];
                uint64_t r1v = S1[r1i];
                if (r1v <= uT) continue;
                uint64_t want = r1v - uT;
                if (j + 1024 < N3 && S3[j + 1024] < want) {
                    j = static_cast<size_t>(std::lower_bound(S3 + j, S3 + N3, want) - S3);
                } else { while (j < N3 && S3[j] < want) ++j; }
                if (j < N3 && S3[j] == want) try_r3r1(j, r1i, OP_SUB, false);
            }
        }

        // Balanced (2+2) R_2_probe op R_2!
        if (enable_bal_r2r2 && !r2_probe_idx.empty()) {
            probe_bal_r2r2_against_r2(T, vl, ws, e1, r2_probe_idx, &cone.forbidden_mask,
                                      cone.v_safe_vals, press, n_sv, anchor_step,
                                      budget, deadline, out_cands);
        }
    }
}

// Targeted Collision-Free Mini-R_2 Fallback strictly from V_non_desc(u) (<= 140 nodes, < 8 ms)!
// Probes cost <= 4 (V op V, R_1 op V, R_2, R_2 op V, R_1 op R_1, R_2 op R_1) with zero forbidden collisions.
static void run_cone_mini_r2_fallback(const Puzzle& p,
                                      const std::vector<DagNode>& dag,
                                      const PostDomCone& cone,
                                      const DagPressureProfile& press,
                                      const Engine1Context& e1_bp_ref,
                                      std::chrono::steady_clock::time_point deadline,
                                      std::vector<CoreRankedCand>& out_cands) {
    const i64 T = static_cast<i64>(dag[cone.u].val);
    const i64 vl = p.value_limit;
    const i128 vl128 = static_cast<i128>(vl);
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int budget = std::min(cone.dom_gain, 4);
    const int anchor_step = (press.valid && cone.u < static_cast<int>(press.pos_of.size()))
                                ? press.pos_of[cone.u]
                                : -1;

    // Pick <= 140 diverse safe nodes from cone.v_safe_ids (all sv first, then lowest bp & spread)
    struct VC { int prio; int w; i64 val; };
    std::vector<VC> vcs;
    vcs.reserve(cone.v_safe_ids.size());
    std::unordered_set<i64> seen_v;
    seen_v.reserve(cone.v_safe_ids.size() * 2 + 16);
    for (int w : cone.v_safe_ids) {
        i64 v = static_cast<i64>(dag[w].val);
        if (!seen_v.insert(v).second) continue;
        int bp = 1;
        if (w < n_sv) bp = 0;
        else if (press.valid) {
            auto it = press.val_bp.find(v);
            if (it != press.val_bp.end()) bp = it->second;
        }
        int pr = (w < n_sv) ? 100000 : ((3 - bp) * 1000 - w);
        vcs.push_back(VC{pr, w, v});
    }
    std::sort(vcs.begin(), vcs.end(), [](const VC& a, const VC& b) {
        if (a.prio != b.prio) return a.prio > b.prio;
        return a.w < b.w;
    });
    const size_t nv = std::min<size_t>(vcs.size(), 140ULL);
    std::vector<i64> V;
    V.reserve(nv);
    for (size_t i = 0; i < nv; ++i) V.push_back(vcs[i].val);

    // Build exact R_1(V) (<= 12,000 sorted entries)
    struct MiniR1 { uint64_t val; uint8_t u; uint8_t v; uint8_t op; };
    std::vector<MiniR1> r1;
    r1.reserve(std::min<size_t>(nv * nv * 3ULL + 32ULL, 40000ULL));
    auto add_r1 = [&](i64 val, uint8_t u, uint8_t v, uint8_t op) {
        if (cone.v_safe_vals.count(val)) return;
        r1.push_back(MiniR1{static_cast<uint64_t>(val), u, v, op});
    };
    for (size_t i = 0; i < nv; ++i) {
        i64 a = V[i], out = 0;
        uint8_t ui = static_cast<uint8_t>(i);
        if (eval_op_safe(OP_ADD, a, a, vl, out)) add_r1(out, ui, ui, OP_ADD);
        if (a > 1 && eval_op_safe(OP_MUL, a, a, vl, out)) add_r1(out, ui, ui, OP_MUL);
        if (a > 1) add_r1(1, ui, ui, OP_DIV);
        for (size_t j = i + 1; j < nv; ++j) {
            i64 b = V[j];
            uint8_t uj = static_cast<uint8_t>(j);
            if (eval_op_safe(OP_ADD, a, b, vl, out)) add_r1(out, ui, uj, OP_ADD);
            if (a > 1 && b > 1 && eval_op_safe(OP_MUL, a, b, vl, out)) add_r1(out, ui, uj, OP_MUL);
            if (a > b) add_r1(a - b, ui, uj, OP_SUB);
            else if (b > a) add_r1(b - a, uj, ui, OP_SUB);
            if (b > 1 && (a % b) == 0) add_r1(a / b, ui, uj, OP_DIV);
            if (a > 1 && (b % a) == 0) add_r1(b / a, uj, ui, OP_DIV);
        }
    }
    std::sort(r1.begin(), r1.end(), [](const MiniR1& a, const MiniR1& b) { return a.val < b.val; });
    r1.erase(std::unique(r1.begin(), r1.end(), [](const MiniR1& a, const MiniR1& b) { return a.val == b.val; }), r1.end());
    if (r1.size() > 12000ULL) {
        std::vector<MiniR1> kept;
        kept.reserve(12000ULL);
        for (size_t k = 0; k < 12000ULL; ++k) kept.push_back(r1[(k * r1.size()) / 12000ULL]);
        r1.swap(kept);
    }
    const size_t nr1 = r1.size();
    if (nr1 == 0 || std::chrono::steady_clock::now() >= deadline) return;

    // Build compact R_2(V) (<= 120,000 sorted entries) from top <= 2,400 R_1 x <= 56 V
    struct MiniR2 { uint64_t val; uint16_t r1i; uint8_t vi; uint8_t op_ord; };
    std::vector<MiniR2> r2;
    r2.reserve(131072ULL);
    const size_t r1_use = std::min<size_t>(nr1, 2400ULL);
    const size_t v_use = std::min<size_t>(nv, 56ULL);
    for (size_t k = 0; k < r1_use && r2.size() < 120000ULL; ++k) {
        if ((k & 255ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
        size_t r1i = (r1_use == nr1) ? k : ((k * nr1) / r1_use);
        i64 a = static_cast<i64>(r1[r1i].val);
        uint16_t r1u = static_cast<uint16_t>(r1i);
        for (size_t vi = 0; vi < v_use && r2.size() < 120000ULL; ++vi) {
            i64 b = V[vi];
            uint8_t v8 = static_cast<uint8_t>(vi);
            i128 s = static_cast<i128>(a) + b;
            if (s <= vl128) r2.push_back(MiniR2{static_cast<uint64_t>(s), r1u, v8, static_cast<uint8_t>(OP_ADD)});
            if (a > b) r2.push_back(MiniR2{static_cast<uint64_t>(a - b), r1u, v8, static_cast<uint8_t>(OP_SUB)});
            else if (b > a) r2.push_back(MiniR2{static_cast<uint64_t>(b - a), r1u, v8, static_cast<uint8_t>(OP_SUB | 4U)});
            if (a > 1 && b > 1) {
                i128 m = static_cast<i128>(a) * b;
                if (m <= vl128) r2.push_back(MiniR2{static_cast<uint64_t>(m), r1u, v8, static_cast<uint8_t>(OP_MUL)});
                if ((a % b) == 0) r2.push_back(MiniR2{static_cast<uint64_t>(a / b), r1u, v8, static_cast<uint8_t>(OP_DIV)});
                if ((b % a) == 0) r2.push_back(MiniR2{static_cast<uint64_t>(b / a), r1u, v8, static_cast<uint8_t>(OP_DIV | 4U)});
            }
        }
    }
    std::sort(r2.begin(), r2.end(), [](const MiniR2& a, const MiniR2& b) { return a.val < b.val; });
    r2.erase(std::unique(r2.begin(), r2.end(), [](const MiniR2& a, const MiniR2& b) { return a.val == b.val; }), r2.end());
    const size_t nr2 = r2.size();

    std::vector<RepairStep> raw;
    raw.reserve(8);
    auto emit_m1 = [&](size_t i) {
        const auto& m = r1[i];
        raw.push_back(RepairStep{static_cast<i64>(m.val), V[m.u], V[m.v], m.op});
    };
    auto emit_m2 = [&](size_t i) {
        const auto& m = r2[i];
        emit_m1(m.r1i);
        uint8_t op = m.op_ord & 3U;
        bool rev = (m.op_ord & 4U) != 0;
        i64 r1v = static_cast<i64>(r1[m.r1i].val);
        i64 vv = V[m.vi];
        raw.push_back(RepairStep{static_cast<i64>(m.val), rev ? vv : r1v, rev ? r1v : vv, op});
    };
    auto commit = [&]() {
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(cone.v_safe_vals, T, vl, raw, clean);
        if (c > 0 && c <= budget) {
            insert_core_cand(out_cands, budget, press, n_sv, anchor_step, cone.v_safe_vals,
                             e1_bp_ref, c, false, std::move(clean));
        }
    };

    auto find_r1 = [&](uint64_t want, size_t& idx_out) -> bool {
        auto it = std::lower_bound(r1.begin(), r1.end(), want,
                                   [](const MiniR1& a, uint64_t w) { return a.val < w; });
        if (it != r1.end() && it->val == want) { idx_out = static_cast<size_t>(it - r1.begin()); return true; }
        return false;
    };
    auto find_r2 = [&](uint64_t want, size_t& idx_out) -> bool {
        auto it = std::lower_bound(r2.begin(), r2.end(), want,
                                   [](const MiniR2& a, uint64_t w) { return a.val < w; });
        if (it != r2.end() && it->val == want) { idx_out = static_cast<size_t>(it - r2.begin()); return true; }
        return false;
    };

    // cost == 2..3: R_1 op V, direct R_2, R_2 op V
    size_t idx = 0;
    if (find_r2(static_cast<uint64_t>(T), idx)) { raw.clear(); emit_m2(idx); commit(); }
    for (i64 v : V) {
        if (T > v && find_r1(static_cast<uint64_t>(T - v), idx)) {
            raw.clear(); emit_m1(idx); raw.push_back(RepairStep{T, T - v, v, OP_ADD}); commit();
        }
        if (static_cast<i128>(T) + v <= vl128 && find_r1(static_cast<uint64_t>(T + v), idx)) {
            raw.clear(); emit_m1(idx); raw.push_back(RepairStep{T, T + v, v, OP_SUB}); commit();
        }
        if (v > T && find_r1(static_cast<uint64_t>(v - T), idx)) {
            raw.clear(); emit_m1(idx); raw.push_back(RepairStep{T, v, v - T, OP_SUB}); commit();
        }
        if (v > 1 && (T % v) == 0 && find_r1(static_cast<uint64_t>(T / v), idx)) {
            raw.clear(); emit_m1(idx); raw.push_back(RepairStep{T, T / v, v, OP_MUL}); commit();
        }
        if (budget >= 3 && nr2 > 0) {
            if (T > v && find_r2(static_cast<uint64_t>(T - v), idx)) {
                raw.clear(); emit_m2(idx); raw.push_back(RepairStep{T, T - v, v, OP_ADD}); commit();
            }
            if (static_cast<i128>(T) + v <= vl128 && find_r2(static_cast<uint64_t>(T + v), idx)) {
                raw.clear(); emit_m2(idx); raw.push_back(RepairStep{T, T + v, v, OP_SUB}); commit();
            }
            if (v > T && find_r2(static_cast<uint64_t>(v - T), idx)) {
                raw.clear(); emit_m2(idx); raw.push_back(RepairStep{T, v, v - T, OP_SUB}); commit();
            }
            if (v > 1 && (T % v) == 0 && find_r2(static_cast<uint64_t>(T / v), idx)) {
                raw.clear(); emit_m2(idx); raw.push_back(RepairStep{T, T / v, v, OP_MUL}); commit();
            }
            if (v > 1 && static_cast<i128>(T) * v <= vl128 && find_r2(static_cast<uint64_t>(T * v), idx)) {
                raw.clear(); emit_m2(idx); raw.push_back(RepairStep{T, T * v, v, OP_DIV}); commit();
            }
        }
    }

    // cost == 3: R_1 op R_1
    const uint64_t uT = static_cast<uint64_t>(T);
    if (budget >= 3) {
        size_t j = nr1 - 1;
        const uint64_t rt = static_cast<uint64_t>(exact_isqrt(T));
        for (size_t i = 0; i < nr1 && r1[i].val <= rt; ++i) {
            if (r1[i].val < 2ULL || (uT % r1[i].val) != 0ULL) continue;
            uint64_t q = uT / r1[i].val;
            while (j > i && r1[j].val > q) --j;
            if (r1[j].val == q) {
                raw.clear(); emit_m1(i); if (j != i) emit_m1(j);
                raw.push_back(RepairStep{T, static_cast<i64>(r1[i].val), static_cast<i64>(q), OP_MUL});
                commit();
            }
        }
        j = nr1 - 1;
        for (size_t i = 0; i < nr1 && r1[i].val <= uT / 2ULL; ++i) {
            uint64_t want = uT - r1[i].val;
            while (j > i && r1[j].val > want) --j;
            if (r1[j].val == want) {
                raw.clear(); emit_m1(i); if (j != i) emit_m1(j);
                raw.push_back(RepairStep{T, static_cast<i64>(r1[i].val), static_cast<i64>(want), OP_ADD});
                commit();
            }
        }
        j = 0;
        for (size_t i = 0; i < nr1; ++i) {
            i128 want128 = static_cast<i128>(r1[i].val) + T;
            if (want128 > vl128) break;
            uint64_t want = static_cast<uint64_t>(want128);
            while (j < nr1 && r1[j].val < want) ++j;
            if (j < nr1 && r1[j].val == want) {
                raw.clear(); emit_m1(j); emit_m1(i);
                raw.push_back(RepairStep{T, static_cast<i64>(want), static_cast<i64>(r1[i].val), OP_SUB});
                commit();
            }
        }
    }

    // cost == 4: R_2 op R_1
    if (budget >= 4 && nr2 > 0 && std::chrono::steady_clock::now() < deadline) {
        int hits = 0;
        size_t j = nr2 - 1;
        for (size_t i = 0; i < nr1 && hits < 6; ++i) {
            uint64_t r1v = r1[i].val;
            if (r1v < 2ULL) continue;
            if (r1v > uT) break;
            if ((uT % r1v) != 0ULL) continue;
            uint64_t q = uT / r1v;
            while (j > 0 && r2[j].val > q) --j;
            if (r2[j].val == q) {
                raw.clear(); emit_m2(j); emit_m1(i);
                raw.push_back(RepairStep{T, static_cast<i64>(q), static_cast<i64>(r1v), OP_MUL});
                commit(); ++hits;
            }
        }
        j = nr2 - 1;
        for (size_t i = 0; i < nr1 && hits < 6; ++i) {
            uint64_t r1v = r1[i].val;
            if (r1v >= uT) break;
            uint64_t want = uT - r1v;
            while (j > 0 && r2[j].val > want) --j;
            if (r2[j].val == want) {
                raw.clear(); emit_m2(j); emit_m1(i);
                raw.push_back(RepairStep{T, static_cast<i64>(want), static_cast<i64>(r1v), OP_ADD});
                commit(); ++hits;
            }
        }
        j = 0;
        for (size_t i = 0; i < nr1 && j < nr2 && hits < 6; ++i) {
            i128 want128 = static_cast<i128>(T) + static_cast<i128>(r1[i].val);
            if (want128 > vl128) break;
            uint64_t want = static_cast<uint64_t>(want128);
            while (j < nr2 && r2[j].val < want) ++j;
            if (j < nr2 && r2[j].val == want) {
                raw.clear(); emit_m2(j); emit_m1(i);
                raw.push_back(RepairStep{T, static_cast<i64>(want), static_cast<i64>(r1[i].val), OP_SUB});
                commit(); ++hits;
            }
        }
        j = 0;
        for (size_t i = 0; i < nr1 && j < nr2 && hits < 6; ++i) {
            uint64_t r1v = r1[i].val;
            if (r1v <= uT) continue;
            uint64_t want = r1v - uT;
            while (j < nr2 && r2[j].val < want) ++j;
            if (j < nr2 && r2[j].val == want) {
                raw.clear(); emit_m2(j); emit_m1(i);
                raw.push_back(RepairStep{T, static_cast<i64>(r1v), static_cast<i64>(want), OP_SUB});
                commit(); ++hits;
            }
        }
    }
}

// ============================================================================
// 8. Engine 2 — Zero-Spill 45-Reg Lossless R_3 (<= 64M) + Stratified R_4 (<= 220M)
//    - 100% ZERO SPILLS: <= 45 live pool regs + 3 physical scratch (s0, s1, s2)
//    - 13-byte compact SoA R_4 with 100% exact recursive `reconstruct_r4`
//    - Depth-Targeted: 5-op (R2 op R2, R4 op V_45), 6-op (R2 op R3, R4 op R1),
//      7-op (R3 op R3, R4 op R2), 8-op STRICTLY gated on eff_budget >= 8:
//      R3 op R4, (R3 op R3) +- V_45, and exact bilinear R3_a +- v * R3_b!
// ============================================================================

struct Engine2Cand {
    int cost = INF_INT;
    bool used_r4 = false;
    std::vector<Instr> instrs;
    std::vector<RepairStep> steps;
    uint8_t out_reg = 0;
};

struct Engine2Context {
    static constexpr size_t MAX_V45 = 45;
    static constexpr size_t MAX_R1 = 8192;
    static constexpr size_t MAX_R2 = 900000;  // fits in 20 bits (<= 1,048,575)

    std::vector<i64> v_vals;
    std::vector<uint8_t> v_regs;
    std::vector<i64> v_sorted;
    std::array<uint8_t, 3> scratch{};
    std::vector<uint8_t> unused_regs;

    std::vector<uint64_t> r1_vals;
    std::vector<uint32_t> r1_recipes;
    std::vector<uint64_t> r2_vals;
    std::vector<uint32_t> r2_recipes;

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
    static inline uint8_t pack_r4_opv(uint8_t v_idx, uint8_t op) {
        return static_cast<uint8_t>((v_idx & 0x3FU) | ((op & 3U) << 6));
    }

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

    // 100% exact 1-scratch recursive reconstruction of any entry in 13-byte R_4!
    bool reconstruct_r4(const SharedGbWorkspace& ws, size_t idx4, uint8_t dst, i64 vl,
                        std::vector<Instr>& ins, std::vector<RepairStep>& st) const {
        if (idx4 >= ws.r4_size) return false;
        const uint64_t val = ws.r4_vals[idx4];
        const uint32_t r3i = ws.r4_r3idx[idx4];
        const uint8_t opv = ws.r4_opv[idx4];
        const uint8_t vi = static_cast<uint8_t>(opv & 0x3FU);
        const uint8_t op = static_cast<uint8_t>((opv >> 6) & 3U);
        if (r3i >= ws.table_size || vi >= v_vals.size()) return false;

        emit_r3(ws.vals[r3i], ws.recipes[r3i], dst, ins, st);
        const i64 a = static_cast<i64>(ws.vals[r3i]);
        const i64 b = v_vals[vi];
        const uint8_t vr = v_regs[vi];
        i64 chk = 0;

        if (op == OP_ADD) {
            if (!eval_op_safe(OP_ADD, a, b, vl, chk) || chk != static_cast<i64>(val)) return false;
            ins.push_back(Instr{OP_ADD, dst, vr, dst});
            st.push_back(RepairStep{chk, a, b, OP_ADD});
        } else if (op == OP_MUL) {
            if (!eval_op_safe(OP_MUL, a, b, vl, chk) || chk != static_cast<i64>(val)) return false;
            ins.push_back(Instr{OP_MUL, dst, vr, dst});
            st.push_back(RepairStep{chk, a, b, OP_MUL});
        } else if (op == OP_SUB) {
            if (a > b && a - b == static_cast<i64>(val)) {
                ins.push_back(Instr{OP_SUB, dst, vr, dst});
                st.push_back(RepairStep{static_cast<i64>(val), a, b, OP_SUB});
            } else if (b > a && b - a == static_cast<i64>(val)) {
                ins.push_back(Instr{OP_SUB, vr, dst, dst});
                st.push_back(RepairStep{static_cast<i64>(val), b, a, OP_SUB});
            } else {
                return false;
            }
        } else {
            if (b > 0 && (a % b) == 0 && (a / b) == static_cast<i64>(val)) {
                ins.push_back(Instr{OP_DIV, dst, vr, dst});
                st.push_back(RepairStep{static_cast<i64>(val), a, b, OP_DIV});
            } else if (a > 0 && (b % a) == 0 && (b / a) == static_cast<i64>(val)) {
                ins.push_back(Instr{OP_DIV, vr, dst, dst});
                st.push_back(RepairStep{static_cast<i64>(val), b, a, OP_DIV});
            } else {
                return false;
            }
        }
        return true;
    }

    inline int probe_vr1(const SharedGbWorkspace& ws, uint64_t x, uint32_t& tag_out) const {
        if (!ws.bloom_e2_vr1.may_have(x)) return -1;
        if (!ws.map_e2_vr1.find(x, tag_out)) return -1;
        return (tag_out & 0x80000000U) ? 1 : 0;
    }

    inline bool probe_r2(const SharedGbWorkspace& ws, uint64_t x, uint32_t& r2_idx_out) const {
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
            if (is_pool[ins.d]) return false;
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

    std::vector<uint8_t> free_regs;
    std::vector<std::pair<i64, uint8_t>> uniq_regs;
    std::unordered_set<i64> seen;
    for (int r = 0; r < R; ++r) {
        if (!def[r] || !seen.insert(regs[r]).second) {
            free_regs.push_back(static_cast<uint8_t>(r));
        } else {
            uniq_regs.push_back({regs[r], static_cast<uint8_t>(r)});
        }
    }

    const size_t max_pool = static_cast<size_t>(std::min<int>(Engine2Context::MAX_V45, R - 3));
    if (uniq_regs.size() > max_pool) {
        std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());
        std::sort(uniq_regs.begin(), uniq_regs.end(), [&](const auto& a, const auto& b) {
            bool sa = sv_set.count(a.first) != 0, sb = sv_set.count(b.first) != 0;
            if (sa != sb) return sa > sb;
            int pa = (bitlen64(a.first) <= 28) ? 0 : 1;
            int pb = (bitlen64(b.first) <= 28) ? 0 : 1;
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
    return !e2.v_vals.empty();
}

static bool build_engine2_tables(const Puzzle& p, const std::vector<Instr>& p_base,
                                 i64 max_target, size_t r3_cap, size_t r4_cap,
                                 int num_threads, SharedGbWorkspace& ws, Engine2Context& e2) {
    if (!extract_v45_from_program(p, p_base, e2)) return false;

    const i64 vl = p.value_limit;
    const i128 vl128 = static_cast<i128>(vl);
    const size_t nv = e2.v_vals.size();

    e2.r1_vals.clear(); e2.r1_recipes.clear();
    e2.r2_vals.clear(); e2.r2_recipes.clear();
    ws.table_size = 0;
    ws.r4_size = 0;

    ws.bloom_e2_vr1.clear();
    ws.map_e2_vr1.clear();
    for (size_t i = 0; i < nv; ++i) {
        u64 uv = static_cast<u64>(e2.v_vals[i]);
        ws.bloom_e2_vr1.add(uv);
        ws.map_e2_vr1.insert_if_absent(uv, static_cast<uint32_t>(i));
    }

    // 1. Build exact R_1(V_45)
    std::vector<std::pair<uint64_t, uint32_t>> r1_raw;
    r1_raw.reserve(nv * nv * 3 + 32);
    auto add_r1 = [&](i64 val, uint8_t i, uint8_t j, uint8_t op) {
        uint32_t dummy = 0;
        if (ws.bloom_e2_vr1.may_have(static_cast<u64>(val)) &&
            ws.map_e2_vr1.find(static_cast<u64>(val), dummy)) return;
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
        std::vector<std::pair<uint64_t, uint32_t>> kept;
        kept.reserve(Engine2Context::MAX_R1);
        for (size_t k = 0; k < Engine2Context::MAX_R1; ++k) {
            kept.push_back(r1_raw[(k * r1_raw.size()) / Engine2Context::MAX_R1]);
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

    // 2. Build exact R_2(V_45) = R_1(V_45) op V_45
    const int T = std::max(1, std::min(num_threads, SharedGbWorkspace::MAX_THREADS));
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
        auto& lv = r2_tv[tid]; auto& lr = r2_tr[tid];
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
                i128 s = static_cast<i128>(a) + b;
                if (s <= vl128) push_r2(static_cast<uint64_t>(s), r1i, v8, OP_ADD, 0);
                if (a > b) push_r2(static_cast<uint64_t>(a - b), r1i, v8, OP_SUB, 0);
                else if (b > a) push_r2(static_cast<uint64_t>(b - a), r1i, v8, OP_SUB, 1);
                if (a > 1 && b > 1) {
                    i128 m = static_cast<i128>(a) * b;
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
        sort_bucket_bounded_ram12(e2.r2_vals.data(), e2.r2_recipes.data(), r2_tot,
                                  ws.plan.lsd_max, sc0.tmp_v, sc0.tmp_r, sc0.hist);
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

    // 3. Build Lossless/Stratified R_3 = R_2 op V_45 (up to 64M entries -> 768 MB!)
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
                i128 s = static_cast<i128>(a) + b;
                if (s <= vl128) ++cnt[val_bucket_512(static_cast<uint64_t>(s))];
                if (a > b) ++cnt[val_bucket_512(static_cast<uint64_t>(a - b))];
                else if (b > a) ++cnt[val_bucket_512(static_cast<uint64_t>(b - a))];
                if (a > 1 && b > 1) {
                    i128 m = static_cast<i128>(a) * b;
                    if (m <= vl128) ++cnt[val_bucket_512(static_cast<uint64_t>(m))];
                    if ((a % b) == 0) ++cnt[val_bucket_512(static_cast<uint64_t>(a / b))];
                    if ((b % a) == 0) ++cnt[val_bucket_512(static_cast<uint64_t>(b / a))];
                }
            }
        }
    }

    std::array<size_t, NUM_BUCKETS> total_cnt{};
    for (int t = 0; t < T; ++t) for (size_t b = 0; b < NUM_BUCKETS; ++b) total_cnt[b] += t_cnt[t][b];
    const size_t safe_r3_cap = std::min(r3_cap, ws.plan.eff_r3_cap);
    std::array<size_t, NUM_BUCKETS> quota{};
    std::array<uint32_t, NUM_BUCKETS> thresh{};
    compute_stratified_quotas(total_cnt, safe_r3_cap, max_target, quota, thresh);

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

    const size_t act3 = ws.safe_resize_primary(cur_off);
    if (act3 < cur_off) {
        for (int t = 0; t < T; ++t) {
            for (size_t b = 0; b < NUM_BUCKETS; ++b) {
                t_off[t][b] = std::min(t_off[t][b], act3);
                t_lim[t][b] = std::min(t_lim[t][b], act3);
            }
        }
        for (size_t b = 0; b <= NUM_BUCKETS; ++b) b_off[b] = std::min(b_off[b], act3);
    }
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
            size_t p_idx = pos[b];
            std::memcpy(out_v + p_idx, bv.data() + static_cast<size_t>(b) * BUF_K, n * sizeof(uint64_t));
            std::memcpy(out_r + p_idx, br.data() + static_cast<size_t>(b) * BUF_K, n * sizeof(uint32_t));
            pos[b] = p_idx + n;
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
                i128 s = static_cast<i128>(a) + b;
                if (s <= vl128) emit_entry(static_cast<uint64_t>(s), Engine2Context::pack_r3(r2i, v8, OP_ADD, 0));
                if (a > b) emit_entry(static_cast<uint64_t>(a - b), Engine2Context::pack_r3(r2i, v8, OP_SUB, 0));
                else if (b > a) emit_entry(static_cast<uint64_t>(b - a), Engine2Context::pack_r3(r2i, v8, OP_SUB, 1));
                if (a > 1 && b > 1) {
                    i128 m = static_cast<i128>(a) * b;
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

    const int sort_T = std::min(T, ws.plan.sort_threads);
    const size_t lsd_max = ws.plan.lsd_max;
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
            size_t base = b_off[b], n = 0;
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
            sort_bucket_bounded_ram12(out_v + base, out_r + base, n, lsd_max, sc.tmp_v, sc.tmp_r, sc.hist);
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
                bv[dst] = bv[i]; br[dst] = best_r;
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
    if (ws.table_size == 0 || r4_cap == 0 || ws.plan.eff_r4_cap == 0) return true;

    // 4. Build Stratified R_4 = R_3_strat op V_45 (13B SoA, up to 220M entries!)
    const size_t safe_r4_cap = std::min(r4_cap, ws.plan.eff_r4_cap);
    const size_t want_r3_seeds = std::max<size_t>(
        2048ULL,
        static_cast<size_t>(static_cast<double>(safe_r4_cap) / std::max(1.0, static_cast<double>(nv) * 1.15)));
    std::vector<uint32_t> r3_seeds;
    if (ws.table_size <= want_r3_seeds) {
        r3_seeds.resize(ws.table_size);
        std::iota(r3_seeds.begin(), r3_seeds.end(), 0U);
    } else {
        // Bucket-stratified R_3_strat selection across 512 buckets
        std::array<size_t, NUM_BUCKETS> r3_bcnt{}, r3_bstart{};
        r3_bcnt.fill(0);
        for (size_t i = 0; i < ws.table_size; ++i) ++r3_bcnt[val_bucket_512(out_v[i])];
        size_t acc = 0;
        for (size_t b = 0; b < NUM_BUCKETS; ++b) { r3_bstart[b] = acc; acc += r3_bcnt[b]; }
        std::array<size_t, NUM_BUCKETS> sq{};
        std::array<uint32_t, NUM_BUCKETS> sth{};
        compute_stratified_quotas(r3_bcnt, want_r3_seeds, max_target, sq, sth);
        r3_seeds.reserve(want_r3_seeds);
        for (size_t b = 0; b < NUM_BUCKETS; ++b) {
            size_t cnt_b = r3_bcnt[b], take_b = sq[b], st_b = r3_bstart[b];
            if (take_b == 0 || cnt_b == 0) continue;
            if (take_b >= cnt_b) {
                for (size_t k = 0; k < cnt_b; ++k) r3_seeds.push_back(static_cast<uint32_t>(st_b + k));
            } else {
                for (size_t k = 0; k < take_b; ++k) {
                    size_t off_k = static_cast<size_t>((static_cast<u128>(k) * cnt_b) / take_b);
                    r3_seeds.push_back(static_cast<uint32_t>(st_b + off_k));
                }
            }
        }
    }

    const size_t nseed = r3_seeds.size();
    if (nseed == 0) return true;
    for (int t = 0; t < T; ++t) t_cnt[t].fill(0);

#ifdef _OPENMP
#pragma omp parallel num_threads(T)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        size_t lo = (nseed * static_cast<size_t>(tid)) / static_cast<size_t>(T);
        size_t hi = (nseed * static_cast<size_t>(tid + 1)) / static_cast<size_t>(T);
        auto& cnt = t_cnt[tid];
        for (size_t si = lo; si < hi; ++si) {
            i64 a = static_cast<i64>(out_v[r3_seeds[si]]);
            for (size_t vi = 0; vi < nv; ++vi) {
                i64 b = v_ptr[vi];
                i128 s = static_cast<i128>(a) + b;
                if (s <= vl128) ++cnt[val_bucket_512(static_cast<uint64_t>(s))];
                if (a > b) ++cnt[val_bucket_512(static_cast<uint64_t>(a - b))];
                else if (b > a) ++cnt[val_bucket_512(static_cast<uint64_t>(b - a))];
                if (a > 1 && b > 1) {
                    i128 m = static_cast<i128>(a) * b;
                    if (m <= vl128) ++cnt[val_bucket_512(static_cast<uint64_t>(m))];
                    if ((a % b) == 0) ++cnt[val_bucket_512(static_cast<uint64_t>(a / b))];
                    if ((b % a) == 0) ++cnt[val_bucket_512(static_cast<uint64_t>(b / a))];
                }
            }
        }
    }

    total_cnt.fill(0);
    for (int t = 0; t < T; ++t) for (size_t b = 0; b < NUM_BUCKETS; ++b) total_cnt[b] += t_cnt[t][b];
    compute_stratified_quotas(total_cnt, safe_r4_cap, max_target, quota, thresh);

    cur_off = 0;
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

    const size_t act4 = ws.safe_resize_r4(cur_off);
    if (act4 == 0) return true;
    if (act4 < cur_off) {
        for (int t = 0; t < T; ++t) {
            for (size_t b = 0; b < NUM_BUCKETS; ++b) {
                t_off[t][b] = std::min(t_off[t][b], act4);
                t_lim[t][b] = std::min(t_lim[t][b], act4);
            }
        }
        for (size_t b = 0; b <= NUM_BUCKETS; ++b) b_off[b] = std::min(b_off[b], act4);
    }

    uint64_t* o4v = ws.r4_vals.data();
    uint32_t* o4r = ws.r4_r3idx.data();
    uint8_t* o4b = ws.r4_opv.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(T)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        size_t lo = (nseed * static_cast<size_t>(tid)) / static_cast<size_t>(T);
        size_t hi = (nseed * static_cast<size_t>(tid + 1)) / static_cast<size_t>(T);
        static constexpr size_t BUF_K = 16;
        std::vector<uint64_t> bv(NUM_BUCKETS * BUF_K);
        std::vector<uint32_t> br(NUM_BUCKETS * BUF_K);
        std::vector<uint8_t> bb(NUM_BUCKETS * BUF_K);
        std::array<uint8_t, NUM_BUCKETS> blen{};
        auto pos = t_off[tid];
        const auto& lim = t_lim[tid];
        auto flush_b = [&](uint32_t b) {
            uint8_t n = blen[b];
            if (!n) return;
            size_t p_idx = pos[b];
            std::memcpy(o4v + p_idx, bv.data() + static_cast<size_t>(b) * BUF_K, n * sizeof(uint64_t));
            std::memcpy(o4r + p_idx, br.data() + static_cast<size_t>(b) * BUF_K, n * sizeof(uint32_t));
            std::memcpy(o4b + p_idx, bb.data() + static_cast<size_t>(b) * BUF_K, n * sizeof(uint8_t));
            pos[b] = p_idx + n;
            blen[b] = 0;
        };
        auto emit4 = [&](uint64_t v, uint32_t r3i, uint8_t opv) {
            uint32_t b = val_bucket_512(v);
            if (pos[b] + blen[b] >= lim[b]) return;
            uint32_t th = thresh[b];
            if (th < 65536U && static_cast<uint32_t>(splitmix64(v) & 0xFFFFULL) >= th) return;
            uint8_t idx = blen[b]++;
            bv[static_cast<size_t>(b) * BUF_K + idx] = v;
            br[static_cast<size_t>(b) * BUF_K + idx] = r3i;
            bb[static_cast<size_t>(b) * BUF_K + idx] = opv;
            if (blen[b] == BUF_K) flush_b(b);
        };
        for (size_t si = lo; si < hi; ++si) {
            uint32_t r3i = r3_seeds[si];
            i64 a = static_cast<i64>(out_v[r3i]);
            for (size_t vi = 0; vi < nv; ++vi) {
                i64 b = v_ptr[vi];
                uint8_t v8 = static_cast<uint8_t>(vi);
                i128 s = static_cast<i128>(a) + b;
                if (s <= vl128) emit4(static_cast<uint64_t>(s), r3i, Engine2Context::pack_r4_opv(v8, OP_ADD));
                if (a > b) emit4(static_cast<uint64_t>(a - b), r3i, Engine2Context::pack_r4_opv(v8, OP_SUB));
                else if (b > a) emit4(static_cast<uint64_t>(b - a), r3i, Engine2Context::pack_r4_opv(v8, OP_SUB));
                if (a > 1 && b > 1) {
                    i128 m = static_cast<i128>(a) * b;
                    if (m <= vl128) emit4(static_cast<uint64_t>(m), r3i, Engine2Context::pack_r4_opv(v8, OP_MUL));
                    if ((a % b) == 0) emit4(static_cast<uint64_t>(a / b), r3i, Engine2Context::pack_r4_opv(v8, OP_DIV));
                    if ((b % a) == 0) emit4(static_cast<uint64_t>(b / a), r3i, Engine2Context::pack_r4_opv(v8, OP_DIV));
                }
            }
        }
        for (uint32_t b = 0; b < NUM_BUCKETS; ++b) {
            flush_b(b);
            t_written[tid][b] = pos[b] - t_off[tid][b];
        }
    }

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
            size_t base = b_off[b], n = 0;
            for (int t = 0; t < T; ++t) {
                size_t w = t_written[t][b];
                if (w == 0) continue;
                size_t src = t_off[t][b];
                if (src != base + n) {
                    std::memmove(o4v + base + n, o4v + src, w * sizeof(uint64_t));
                    std::memmove(o4r + base + n, o4r + src, w * sizeof(uint32_t));
                    std::memmove(o4b + base + n, o4b + src, w * sizeof(uint8_t));
                }
                n += w;
            }
            if (n == 0) { uniq_len[b] = 0; continue; }
            sort_bucket_bounded_ram13(o4v + base, o4r + base, o4b + base, n, lsd_max,
                                      sc.tmp_v, sc.tmp_r, sc.tmp_b, sc.hist);
            size_t dst = 0;
            uint64_t* bv = o4v + base;
            uint32_t* br = o4r + base;
            uint8_t* bb = o4b + base;
            for (size_t i = 0; i < n; ) {
                size_t j = i + 1;
                uint32_t best_r = br[i];
                uint8_t best_b = bb[i];
                while (j < n && bv[j] == bv[i]) {
                    if (br[j] < best_r || (br[j] == best_r && bb[j] < best_b)) {
                        best_r = br[j]; best_b = bb[j];
                    }
                    ++j;
                }
                bv[dst] = bv[i]; br[dst] = best_r; bb[dst] = best_b;
                ++dst;
                i = j;
            }
            uniq_len[b] = dst;
        }
    }

    size_t tot4 = 0;
    for (size_t b = 0; b < NUM_BUCKETS; ++b) {
        size_t u = uniq_len[b];
        if (u == 0) continue;
        size_t src = b_off[b];
        if (src != tot4) {
            std::memmove(o4v + tot4, o4v + src, u * sizeof(uint64_t));
            std::memmove(o4r + tot4, o4r + src, u * sizeof(uint32_t));
            std::memmove(o4b + tot4, o4b + src, u * sizeof(uint8_t));
        }
        tot4 += u;
    }
    ws.r4_size = tot4;
    return true;
}

// Parallel Multi-Target MITM on Lossless R_3 + Stratified R_4 (Engine 2 — ZERO SPILLS!)
static void run_engine2_mitm(const Puzzle& p, const std::vector<i64>& targets,
                             const std::vector<int>& budgets,
                             const SharedGbWorkspace& ws, const Engine2Context& e2,
                             int num_threads, int max_div_transforms,
                             std::chrono::steady_clock::time_point deadline,
                             std::vector<Engine2Cand>& best_out) {
    const size_t NT = targets.size();
    const i64 vl = p.value_limit;
    const i128 vl128 = static_cast<i128>(vl);
    const size_t N3 = ws.table_size;
    const uint64_t* S3 = ws.vals.data();
    const uint32_t* R3 = ws.recipes.data();
    const size_t N4 = ws.r4_size;
    const uint64_t* S4 = ws.r4_vals.data();
    const size_t N2 = e2.r2_vals.size();
    const uint64_t* S2 = e2.r2_vals.data();
    const size_t N1 = e2.r1_vals.size();
    const uint64_t* S1 = e2.r1_vals.data();
    const uint8_t s0 = e2.scratch[0];
    const uint8_t s1 = e2.scratch[1];

    best_out.assign(NT, Engine2Cand{});
    if (NT == 0) return;

    struct XForm { i64 X; i64 d; uint8_t d_vidx; int div_op; };
    std::vector<std::vector<XForm>> xforms(NT);
    for (size_t ti = 0; ti < NT; ++ti) {
        i64 T = targets[ti];
        xforms[ti].push_back(XForm{T, 1, 0, 0});
        if (budgets[ti] >= 6) {
            for (size_t vi = 0; vi < e2.v_vals.size(); ++vi) {
                i64 d = e2.v_vals[vi];
                if (d < 2) continue;
                if (d > 16) break;
                i128 xd = static_cast<i128>(T) * d;
                if (xd > vl128) break;
                xforms[ti].push_back(XForm{static_cast<i64>(xd), d, static_cast<uint8_t>(vi), 1});
                if (static_cast<int>(xforms[ti].size()) >= 1 + max_div_transforms) break;
            }
        }
    }

    auto try_update = [&](Engine2Cand& dst, i64 T, int budget, bool used_r4,
                          std::vector<Instr>&& ins, std::vector<RepairStep>&& st) {
        int c = static_cast<int>(ins.size());
        if (c > budget || c >= dst.cost) return;
        if (!e2.verify_zero_spill_cand(p, T, ins)) return;
        dst.cost = c;
        dst.used_r4 = used_r4;
        dst.instrs = std::move(ins);
        dst.steps = std::move(st);
        dst.out_reg = s0;
    };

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

    const int T_threads = std::max(1, std::min(num_threads, SharedGbWorkspace::MAX_THREADS));

    // Wave 1 (<= 6/7-op fast hits): 0..4-op, 5-op R2 op R2 (+,-,*,/) & R4 op V_45,
    // 6-op R2 op R3 (+,-,*,/) & R4 op R1, 7-op (R2 op R3)+-V_45 & R4 op R2!
    struct FastJob { size_t ti; size_t xi; };
    std::vector<FastJob> fjobs;
    for (size_t ti = 0; ti < NT; ++ti) {
        if (budgets[ti] < 0) continue;
        for (size_t xi = 0; xi < xforms[ti].size(); ++xi) fjobs.push_back(FastJob{ti, xi});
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
        ins.reserve(12); st.reserve(12);

        // 0..1-op: V_45 / R1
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
                if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
            }
            try_update(loc, T, budget, false, std::move(ins), std::move(st));
        }
        // 2-op: R2
        uint32_t r2i = 0;
        if (2 + xf.div_op < std::min(budget + 1, loc.cost) && e2.probe_r2(ws, static_cast<uint64_t>(X), r2i)) {
            ins.clear(); st.clear();
            e2.emit_r2(r2i, s0, ins, st);
            append_rem_and_div(ins, st, X, X, T, xf, false, 0, 0, false);
            try_update(loc, T, budget, false, std::move(ins), std::move(st));
        }
        // 3-op: S_r3
        uint32_t r3rec = 0;
        if (3 + xf.div_op < std::min(budget + 1, loc.cost) && ws.binary_search_primary(static_cast<uint64_t>(X), r3rec)) {
            ins.clear(); st.clear();
            e2.emit_r3(static_cast<uint64_t>(X), r3rec, s0, ins, st);
            append_rem_and_div(ins, st, X, X, T, xf, false, 0, 0, false);
            try_update(loc, T, budget, false, std::move(ins), std::move(st));
        }
        // 4-op: S_r4 direct hit OR R3 op V_45
        size_t idx4 = 0;
        if (4 + xf.div_op < std::min(budget + 1, loc.cost) && N4 > 0 &&
            ws.binary_search_r4(static_cast<uint64_t>(X), idx4)) {
            ins.clear(); st.clear();
            if (e2.reconstruct_r4(ws, idx4, s0, vl, ins, st)) {
                append_rem_and_div(ins, st, X, X, T, xf, false, 0, 0, false);
                try_update(loc, T, budget, true, std::move(ins), std::move(st));
            }
        }
        if (4 + xf.div_op < std::min(budget + 1, loc.cost) && N3 > 0) {
            for (size_t vi = 0; vi < e2.v_vals.size(); ++vi) {
                i64 v = e2.v_vals[vi];
                uint8_t vr = e2.v_regs[vi];
                if (X > v && ws.binary_search_primary(static_cast<uint64_t>(X - v), r3rec)) {
                    ins.clear(); st.clear();
                    e2.emit_r3(static_cast<uint64_t>(X - v), r3rec, s0, ins, st);
                    ins.push_back(Instr{OP_ADD, s0, vr, s0}); st.push_back(RepairStep{X, X - v, v, OP_ADD});
                    if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                    try_update(loc, T, budget, false, std::move(ins), std::move(st));
                }
                if (static_cast<i128>(X) + v <= vl128 && ws.binary_search_primary(static_cast<uint64_t>(X + v), r3rec)) {
                    ins.clear(); st.clear();
                    e2.emit_r3(static_cast<uint64_t>(X + v), r3rec, s0, ins, st);
                    ins.push_back(Instr{OP_SUB, s0, vr, s0}); st.push_back(RepairStep{X, X + v, v, OP_SUB});
                    if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                    try_update(loc, T, budget, false, std::move(ins), std::move(st));
                }
                if (v > X && ws.binary_search_primary(static_cast<uint64_t>(v - X), r3rec)) {
                    ins.clear(); st.clear();
                    e2.emit_r3(static_cast<uint64_t>(v - X), r3rec, s0, ins, st);
                    ins.push_back(Instr{OP_SUB, vr, s0, s0}); st.push_back(RepairStep{X, v, v - X, OP_SUB});
                    if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                    try_update(loc, T, budget, false, std::move(ins), std::move(st));
                }
                if (v > 1 && (X % v) == 0 && ws.binary_search_primary(static_cast<uint64_t>(X / v), r3rec)) {
                    ins.clear(); st.clear();
                    e2.emit_r3(static_cast<uint64_t>(X / v), r3rec, s0, ins, st);
                    ins.push_back(Instr{OP_MUL, s0, vr, s0}); st.push_back(RepairStep{X, X / v, v, OP_MUL});
                    if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                    try_update(loc, T, budget, false, std::move(ins), std::move(st));
                }
                if (v > 1 && static_cast<i128>(X) * v <= vl128 && ws.binary_search_primary(static_cast<uint64_t>(X * v), r3rec)) {
                    ins.clear(); st.clear();
                    e2.emit_r3(static_cast<uint64_t>(X * v), r3rec, s0, ins, st);
                    ins.push_back(Instr{OP_DIV, s0, vr, s0}); st.push_back(RepairStep{X, X * v, v, OP_DIV});
                    if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                    try_update(loc, T, budget, false, std::move(ins), std::move(st));
                }
            }
        }

        // 5-op: R_4 op V_45 (FAST! <= 45 binary searches -> hits 40b/50b fast!)
        if (5 + xf.div_op < std::min(budget + 1, loc.cost) && N4 > 0) {
            for (size_t vi = 0; vi < e2.v_vals.size(); ++vi) {
                i64 v = e2.v_vals[vi];
                uint8_t vr = e2.v_regs[vi];
                if (X > v && ws.binary_search_r4(static_cast<uint64_t>(X - v), idx4)) {
                    ins.clear(); st.clear();
                    if (e2.reconstruct_r4(ws, idx4, s0, vl, ins, st)) {
                        ins.push_back(Instr{OP_ADD, s0, vr, s0}); st.push_back(RepairStep{X, X - v, v, OP_ADD});
                        if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                        try_update(loc, T, budget, true, std::move(ins), std::move(st));
                    }
                }
                if (static_cast<i128>(X) + v <= vl128 && ws.binary_search_r4(static_cast<uint64_t>(X + v), idx4)) {
                    ins.clear(); st.clear();
                    if (e2.reconstruct_r4(ws, idx4, s0, vl, ins, st)) {
                        ins.push_back(Instr{OP_SUB, s0, vr, s0}); st.push_back(RepairStep{X, X + v, v, OP_SUB});
                        if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                        try_update(loc, T, budget, true, std::move(ins), std::move(st));
                    }
                }
                if (v > X && ws.binary_search_r4(static_cast<uint64_t>(v - X), idx4)) {
                    ins.clear(); st.clear();
                    if (e2.reconstruct_r4(ws, idx4, s0, vl, ins, st)) {
                        ins.push_back(Instr{OP_SUB, vr, s0, s0}); st.push_back(RepairStep{X, v, v - X, OP_SUB});
                        if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                        try_update(loc, T, budget, true, std::move(ins), std::move(st));
                    }
                }
                if (v > 1 && (X % v) == 0 && ws.binary_search_r4(static_cast<uint64_t>(X / v), idx4)) {
                    ins.clear(); st.clear();
                    if (e2.reconstruct_r4(ws, idx4, s0, vl, ins, st)) {
                        ins.push_back(Instr{OP_MUL, s0, vr, s0}); st.push_back(RepairStep{X, X / v, v, OP_MUL});
                        if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                        try_update(loc, T, budget, true, std::move(ins), std::move(st));
                    }
                }
                if (v > 1 && static_cast<i128>(X) * v <= vl128 && ws.binary_search_r4(static_cast<uint64_t>(X * v), idx4)) {
                    ins.clear(); st.clear();
                    if (e2.reconstruct_r4(ws, idx4, s0, vl, ins, st)) {
                        ins.push_back(Instr{OP_DIV, s0, vr, s0}); st.push_back(RepairStep{X, X * v, v, OP_DIV});
                        if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                        try_update(loc, T, budget, true, std::move(ins), std::move(st));
                    }
                }
            }
        }

        // 5-op: R_2 op R_2 (+, -, *, / exact!) + 6-op +- V_45 + 7-op +- R1
        if (N2 > 0 && 5 + xf.div_op < std::min(budget + 1, loc.cost)) {
            auto check_r2r2 = [&](size_t ia, size_t ib, uint8_t mid_op, i128 mv128) {
                if (mv128 < 1 || mv128 > vl128) return;
                i64 mv = static_cast<i64>(mv128);
                int cur_lim = std::min(budget, loc.cost - 1);
                if (mv == X) {
                    if (5 + xf.div_op > cur_lim) return;
                    ins.clear(); st.clear();
                    e2.emit_r2(static_cast<uint32_t>(ia), s0, ins, st);
                    if (ib != ia) { e2.emit_r2(static_cast<uint32_t>(ib), s1, ins, st); ins.push_back(Instr{mid_op, s0, s1, s0}); }
                    else ins.push_back(Instr{mid_op, s0, s0, s0});
                    st.push_back(RepairStep{mv, static_cast<i64>(S2[ia]), static_cast<i64>(S2[ib]), mid_op});
                    append_rem_and_div(ins, st, mv, X, T, xf, false, 0, 0, false);
                    try_update(loc, T, budget, false, std::move(ins), std::move(st));
                    return;
                }
                if (6 + xf.div_op > cur_lim) return;
                i64 rem = (mv < X) ? (X - mv) : (mv - X);
                uint32_t rtag = 0;
                int cr = e2.probe_vr1(ws, static_cast<uint64_t>(rem), rtag);
                if (cr >= 0 && 6 + cr + xf.div_op <= cur_lim) {
                    ins.clear(); st.clear();
                    e2.emit_r2(static_cast<uint32_t>(ia), s0, ins, st);
                    if (ib != ia) { e2.emit_r2(static_cast<uint32_t>(ib), s1, ins, st); ins.push_back(Instr{mid_op, s0, s1, s0}); }
                    else ins.push_back(Instr{mid_op, s0, s0, s0});
                    st.push_back(RepairStep{mv, static_cast<i64>(S2[ia]), static_cast<i64>(S2[ib]), mid_op});
                    append_rem_and_div(ins, st, mv, X, T, xf, true, rem, rtag, mv < X);
                    try_update(loc, T, budget, false, std::move(ins), std::move(st));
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
            // Exact R2 / R2 (5-op!)
            for (size_t i = 0; i < N2; ++i) {
                i128 num128 = static_cast<i128>(X) * S2[i];
                if (num128 > vl128) break;
                uint32_t num_idx = 0;
                if (e2.probe_r2(ws, static_cast<uint64_t>(num128), num_idx)) {
                    check_r2r2(num_idx, i, OP_DIV, X);
                }
            }
        }

        // 6-op: R_4 op R_1 (galloping two-pointer over sorted R_1 and S_r4!)
        if (N4 > 0 && N1 > 0 && 6 + xf.div_op < std::min(budget + 1, loc.cost)) {
            auto emit_r4_r1 = [&](size_t j4, size_t i1, uint8_t mid_op, bool rev_sub) {
                if (6 + xf.div_op >= std::min(budget + 1, loc.cost)) return;
                ins.clear(); st.clear();
                if (!e2.reconstruct_r4(ws, j4, s0, vl, ins, st)) return;
                e2.emit_r1(static_cast<uint32_t>(i1), s1, ins, st);
                ins.push_back(Instr{mid_op, rev_sub ? s1 : s0, rev_sub ? s0 : s1, s0});
                i64 a = rev_sub ? static_cast<i64>(S1[i1]) : static_cast<i64>(S4[j4]);
                i64 b = rev_sub ? static_cast<i64>(S4[j4]) : static_cast<i64>(S1[i1]);
                st.push_back(RepairStep{X, a, b, mid_op});
                if (xf.div_op) { ins.push_back(Instr{OP_DIV, s0, e2.v_regs[xf.d_vidx], s0}); st.push_back(RepairStep{T, X, xf.d, OP_DIV}); }
                try_update(loc, T, budget, true, std::move(ins), std::move(st));
            };
            // R4 * R1
            size_t j = N4 - 1;
            for (size_t i = 0; i < N1; ++i) {
                uint64_t r1v = S1[i];
                if (r1v < 2) continue;
                if (r1v > static_cast<uint64_t>(X)) break;
                if ((X % static_cast<i64>(r1v)) != 0) continue;
                uint64_t q = static_cast<uint64_t>(X) / r1v;
                if (j >= 1024 && S4[j - 1024] > q) {
                    j = static_cast<size_t>(std::upper_bound(S4, S4 + j + 1, q) - S4);
                    if (j > 0) --j;
                } else { while (j > 0 && S4[j] > q) --j; }
                if (S4[j] == q) emit_r4_r1(j, i, OP_MUL, false);
            }
            // R4 + R1
            j = N4 - 1;
            for (size_t i = 0; i < N1; ++i) {
                uint64_t r1v = S1[i];
                if (r1v >= static_cast<uint64_t>(X)) break;
                uint64_t want = static_cast<uint64_t>(X) - r1v;
                if (j >= 1024 && S4[j - 1024] > want) {
                    j = static_cast<size_t>(std::upper_bound(S4, S4 + j + 1, want) - S4);
                    if (j > 0) --j;
                } else { while (j > 0 && S4[j] > want) --j; }
                if (S4[j] == want) emit_r4_r1(j, i, OP_ADD, false);
            }
            // R4 - R1
            j = 0;
            for (size_t i = 0; i < N1; ++i) {
                i128 want128 = static_cast<i128>(X) + S1[i];
                if (want128 > vl128) break;
                uint64_t want = static_cast<uint64_t>(want128);
                if (j + 1024 < N4 && S4[j + 1024] < want) j = static_cast<size_t>(std::lower_bound(S4 + j, S4 + N4, want) - S4);
                else { while (j < N4 && S4[j] < want) ++j; }
                if (j < N4 && S4[j] == want) emit_r4_r1(j, i, OP_SUB, false);
            }
            // R1 - R4
            j = 0;
            for (size_t i = 0; i < N1; ++i) {
                if (S1[i] <= static_cast<uint64_t>(X)) continue;
                uint64_t want = S1[i] - static_cast<uint64_t>(X);
                if (j + 1024 < N4 && S4[j + 1024] < want) j = static_cast<size_t>(std::lower_bound(S4 + j, S4 + N4, want) - S4);
                else { while (j < N4 && S4[j] < want) ++j; }
                if (j < N4 && S4[j] == want) emit_r4_r1(j, i, OP_SUB, true);
            }
            // R4 / R1
            j = 0;
            for (size_t i = 0; i < N1; ++i) {
                if (S1[i] < 2) continue;
                i128 want128 = static_cast<i128>(X) * S1[i];
                if (want128 > vl128) break;
                uint64_t want = static_cast<uint64_t>(want128);
                if (j + 1024 < N4 && S4[j + 1024] < want) j = static_cast<size_t>(std::lower_bound(S4 + j, S4 + N4, want) - S4);
                else { while (j < N4 && S4[j] < want) ++j; }
                if (j < N4 && S4[j] == want) emit_r4_r1(j, i, OP_DIV, false);
            }
        }

        // 6-op: R_2 op R_3 (+,-,*,/ exact) + 7-op (R_2 op R_3) +- V_45 + 8-op (gated!) +- R_1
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
                    try_update(loc, T, budget, false, std::move(ins), std::move(st));
                    return;
                }
                if (7 + xf.div_op > cur_lim) return;
                i64 rem = (mv < X) ? (X - mv) : (mv - X);
                uint32_t rtag = 0;
                int cr = e2.probe_vr1(ws, static_cast<uint64_t>(rem), rtag);
                if (cr >= 0 && 7 + cr + xf.div_op <= cur_lim) {
                    emit_mid();
                    append_rem_and_div(ins, st, mv, X, T, xf, true, rem, rtag, mv < X);
                    try_update(loc, T, budget, false, std::move(ins), std::move(st));
                }
            };
            const u128 X128 = static_cast<u128>(X);
            size_t j = N3 - 1;
            for (size_t i = 0; i < N2; ++i) {
                if ((i & 32767ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                uint64_t s2v = S2[i];
                if (s2v < 2) continue;
                u128 s2_128 = static_cast<u128>(s2v);
                if (s2_128 > X128) break;
                if (j >= 1024 && s2_128 * S3[j - 1024] > X128) {
                    j = static_cast<size_t>(std::upper_bound(S3, S3 + j + 1, static_cast<uint64_t>(X) / s2v) - S3);
                    if (j > 0) --j;
                } else { while (j > 0 && s2_128 * S3[j] > X128) --j; }
                check_r3r2(j, i, OP_MUL, false, static_cast<i128>(S3[j]) * s2v);
                if (j + 1 < N3) check_r3r2(j + 1, i, OP_MUL, false, static_cast<i128>(S3[j + 1]) * s2v);
            }
            j = N3 - 1;
            for (size_t i = 0; i < N2; ++i) {
                if ((i & 32767ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                uint64_t s2v = S2[i];
                if (s2v >= static_cast<uint64_t>(X)) break;
                uint64_t want = static_cast<uint64_t>(X) - s2v;
                if (j >= 1024 && S3[j - 1024] > want) {
                    j = static_cast<size_t>(std::upper_bound(S3, S3 + j + 1, want) - S3);
                    if (j > 0) --j;
                } else { while (j > 0 && S3[j] > want) --j; }
                check_r3r2(j, i, OP_ADD, false, static_cast<i128>(S3[j]) + s2v);
                if (j + 1 < N3) check_r3r2(j + 1, i, OP_ADD, false, static_cast<i128>(S3[j + 1]) + s2v);
            }
            j = 0;
            for (size_t i = 0; i < N2; ++i) {
                if ((i & 32767ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                i128 want128 = static_cast<i128>(X) + S2[i];
                if (want128 > vl128) break;
                uint64_t want = static_cast<uint64_t>(want128);
                if (j + 1024 < N3 && S3[j + 1024] < want) j = static_cast<size_t>(std::lower_bound(S3 + j, S3 + N3, want) - S3);
                else { while (j < N3 && S3[j] < want) ++j; }
                if (j < N3) check_r3r2(j, i, OP_SUB, false, static_cast<i128>(S3[j]) - S2[i]);
                if (j > 0 && S3[j - 1] > S2[i]) check_r3r2(j - 1, i, OP_SUB, false, static_cast<i128>(S3[j - 1]) - S2[i]);
            }
            j = 0;
            for (size_t i = 0; i < N2; ++i) {
                if (S2[i] <= static_cast<uint64_t>(X)) continue;
                uint64_t want = S2[i] - static_cast<uint64_t>(X);
                if (j + 1024 < N3 && S3[j + 1024] < want) j = static_cast<size_t>(std::lower_bound(S3 + j, S3 + N3, want) - S3);
                else { while (j < N3 && S3[j] < want) ++j; }
                if (j < N3 && S2[i] > S3[j]) check_r3r2(j, i, OP_SUB, true, static_cast<i128>(S2[i]) - S3[j]);
                if (j > 0 && S2[i] > S3[j - 1]) check_r3r2(j - 1, i, OP_SUB, true, static_cast<i128>(S2[i]) - S3[j - 1]);
            }
            // Exact R3 / R2 (6-op!)
            j = 0;
            for (size_t i = 0; i < N2; ++i) {
                if (S2[i] < 2) continue;
                i128 want128 = static_cast<i128>(X) * S2[i];
                if (want128 > vl128) break;
                uint64_t want = static_cast<uint64_t>(want128);
                if (j + 1024 < N3 && S3[j + 1024] < want) j = static_cast<size_t>(std::lower_bound(S3 + j, S3 + N3, want) - S3);
                else { while (j < N3 && S3[j] < want) ++j; }
                if (j < N3 && S3[j] == want) check_r3r2(j, i, OP_DIV, false, X);
            }
        }

        // 7-op: R_4 op R_2 exact (only for X == T when 7 <= min(budget, loc.cost-1))
        if (N4 > 0 && N2 > 0 && xf.div_op == 0 && 7 < std::min(budget + 1, loc.cost)) {
            auto emit_r4_r2 = [&](size_t j4, size_t i2, uint8_t mid_op, bool rev_sub) {
                if (7 >= std::min(budget + 1, loc.cost)) return;
                ins.clear(); st.clear();
                if (!e2.reconstruct_r4(ws, j4, s0, vl, ins, st)) return;
                e2.emit_r2(static_cast<uint32_t>(i2), s1, ins, st);
                ins.push_back(Instr{mid_op, rev_sub ? s1 : s0, rev_sub ? s0 : s1, s0});
                i64 a = rev_sub ? static_cast<i64>(S2[i2]) : static_cast<i64>(S4[j4]);
                i64 b = rev_sub ? static_cast<i64>(S4[j4]) : static_cast<i64>(S2[i2]);
                st.push_back(RepairStep{X, a, b, mid_op});
                try_update(loc, T, budget, true, std::move(ins), std::move(st));
            };
            // R4 * R2 (only where X % s2 == 0 — blazing fast!)
            size_t j = N4 - 1;
            for (size_t i = 0; i < N2; ++i) {
                if ((i & 32767ULL) == 0 && (std::chrono::steady_clock::now() >= deadline || loc.cost <= 7)) break;
                uint64_t s2v = S2[i];
                if (s2v < 2) continue;
                if (s2v > static_cast<uint64_t>(X)) break;
                if ((X % static_cast<i64>(s2v)) != 0) continue;
                uint64_t q = static_cast<uint64_t>(X) / s2v;
                if (j >= 1024 && S4[j - 1024] > q) {
                    j = static_cast<size_t>(std::upper_bound(S4, S4 + j + 1, q) - S4);
                    if (j > 0) --j;
                } else { while (j > 0 && S4[j] > q) --j; }
                if (S4[j] == q) emit_r4_r2(j, i, OP_MUL, false);
            }
            // R4 + R2
            j = N4 - 1;
            for (size_t i = 0; i < N2; ++i) {
                if ((i & 16383ULL) == 0 && (std::chrono::steady_clock::now() >= deadline || loc.cost <= 7)) break;
                uint64_t s2v = S2[i];
                if (s2v >= static_cast<uint64_t>(X)) break;
                uint64_t want = static_cast<uint64_t>(X) - s2v;
                if (j >= 1024 && S4[j - 1024] > want) {
                    j = static_cast<size_t>(std::upper_bound(S4, S4 + j + 1, want) - S4);
                    if (j > 0) --j;
                } else { while (j > 0 && S4[j] > want) --j; }
                if (S4[j] == want) emit_r4_r2(j, i, OP_ADD, false);
            }
            // R4 - R2
            j = 0;
            for (size_t i = 0; i < N2; ++i) {
                if ((i & 16383ULL) == 0 && (std::chrono::steady_clock::now() >= deadline || loc.cost <= 7)) break;
                i128 want128 = static_cast<i128>(X) + S2[i];
                if (want128 > vl128) break;
                uint64_t want = static_cast<uint64_t>(want128);
                if (j + 1024 < N4 && S4[j + 1024] < want) j = static_cast<size_t>(std::lower_bound(S4 + j, S4 + N4, want) - S4);
                else { while (j < N4 && S4[j] < want) ++j; }
                if (j < N4 && S4[j] == want) emit_r4_r2(j, i, OP_SUB, false);
            }
        }
    }

    for (size_t ji = 0; ji < fjobs.size(); ++ji) {
        size_t ti = fjobs[ji].ti;
        if (fres[ji].cost < best_out[ti].cost) best_out[ti] = std::move(fres[ji]);
    }
    if (N3 == 0 || std::chrono::steady_clock::now() >= deadline) return;

    // Wave 2: Lossless R_3 op R_3 (7-op exact, + 8-op (R_3 op R_3) +- V_45 ONLY if eff_budget >= 8!)
    // + Strictly Gated 8-op (ONLY eff_budget >= 8!): R_3 op R_4 & Exact Bilinear R_3_a +- v * R_3_b!
    struct MassiveJob {
        size_t ti;
        size_t xi;
        uint8_t kind;   // 0..2: R3*R3, R3+R3, R3-R3; 3..6: R3*R4, R3+R4, R4-R3, R3-R4; 7: Bilinear R3 +- v*R3
        int eff_budget;
    };
    std::vector<MassiveJob> mjobs;
    // Priority A: 7-op R_3 op R_3 for X == T first (highest ROI for ex == 8 -> 7!)
    for (size_t xi_pass = 0; xi_pass < 4; ++xi_pass) {
        for (size_t ti = 0; ti < NT; ++ti) {
            if (xi_pass >= xforms[ti].size()) continue;
            const auto& xf = xforms[ti][xi_pass];
            int eb = std::min(budgets[ti], best_out[ti].cost - 1);
            if (7 + xf.div_op > eb) continue;
            if (xf.div_op > 0 && best_out[ti].cost <= 7) continue;
            for (uint8_t opk = 0; opk < 3; ++opk) mjobs.push_back(MassiveJob{ti, xi_pass, opk, eb});
        }
    }
    // Priority B: Strictly gated 8-op engines (ONLY when eff_budget >= 8 and X == T!)
    for (size_t ti = 0; ti < NT; ++ti) {
        int eb = std::min(budgets[ti], best_out[ti].cost - 1);
        if (eb < 8) continue;
        if (N4 > 0) {
            for (uint8_t k = 3; k <= 6; ++k) mjobs.push_back(MassiveJob{ti, 0, k, eb});
        }
        mjobs.push_back(MassiveJob{ti, 0, 7, eb});  // Bilinear R_3_a +- v * R_3_b!
    }
    if (mjobs.empty()) return;

    // Pick up to 12 small/medium distinct multipliers v in V_45 for bilinear R_3_a +- v * R_3_b
    std::vector<std::pair<i64, uint8_t>> bilin_vs;
    for (size_t vi = 0; vi < e2.v_vals.size() && bilin_vs.size() < 12; ++vi) {
        if (e2.v_vals[vi] >= 2 && e2.v_vals[vi] <= 1000000) {
            bilin_vs.push_back({e2.v_vals[vi], e2.v_regs[vi]});
        }
    }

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
        ins.reserve(12); st.reserve(12);

        if (job.kind <= 2) {
            // R_3 op R_3 (7-op exact, plus 8-op +- V_45 ONLY when 8 + xf.div_op <= eb!)
            const bool allow_v45_rem = (8 + xf.div_op <= eb);
            auto check_crossing = [&](size_t ia, size_t ib, uint8_t mid_op, i128 mv128) {
                if (mv128 < 1 || mv128 > vl128) return;
                int cur_lim = std::min(eb, loc.cost - 1);
                if (7 + xf.div_op > cur_lim) return;
                i64 mv = static_cast<i64>(mv128);
                if (mv == X) {
                    ins.clear(); st.clear();
                    e2.emit_r3(S3[ia], R3[ia], s0, ins, st);
                    if (ib != ia) { e2.emit_r3(S3[ib], R3[ib], s1, ins, st); ins.push_back(Instr{mid_op, s0, s1, s0}); }
                    else ins.push_back(Instr{mid_op, s0, s0, s0});
                    st.push_back(RepairStep{mv, static_cast<i64>(S3[ia]), static_cast<i64>(S3[ib]), mid_op});
                    append_rem_and_div(ins, st, mv, X, T, xf, false, 0, 0, false);
                    try_update(loc, T, eb, false, std::move(ins), std::move(st));
                    return;
                }
                if (!allow_v45_rem || 8 + xf.div_op > cur_lim) return;
                i64 rem = (mv < X) ? (X - mv) : (mv - X);
                if (!ws.bloom_e2_vr1.may_have(static_cast<uint64_t>(rem))) return;
                uint32_t rtag = 0;
                if (!ws.map_e2_vr1.find(static_cast<uint64_t>(rem), rtag)) return;
                // Strictly V_45 only (no 9-op R_1 sweep!) unless eb >= 9
                bool is_r1 = (rtag & 0x80000000U) != 0;
                if (is_r1 && (9 + xf.div_op > cur_lim)) return;
                ins.clear(); st.clear();
                e2.emit_r3(S3[ia], R3[ia], s0, ins, st);
                if (ib != ia) { e2.emit_r3(S3[ib], R3[ib], s1, ins, st); ins.push_back(Instr{mid_op, s0, s1, s0}); }
                else ins.push_back(Instr{mid_op, s0, s0, s0});
                st.push_back(RepairStep{mv, static_cast<i64>(S3[ia]), static_cast<i64>(S3[ib]), mid_op});
                append_rem_and_div(ins, st, mv, X, T, xf, true, rem, rtag, mv < X);
                try_update(loc, T, eb, false, std::move(ins), std::move(st));
            };

            if (job.kind == 0) {
                const uint64_t rt = static_cast<uint64_t>(exact_isqrt(X));
                const u128 X128 = static_cast<u128>(X);
                const uint64_t smax = S3[N3 - 1];
                uint64_t min_si = (smax > 0) ? (static_cast<uint64_t>(X) / smax) : 0ULL;
                if (min_si > 1) --min_si;
                size_t i_start = static_cast<size_t>(std::lower_bound(S3, S3 + N3, min_si) - S3);
                size_t j = N3 - 1;
                for (size_t i = i_start; i < N3 && S3[i] <= rt; ++i) {
                    if ((i & 65535ULL) == 0 && (std::chrono::steady_clock::now() >= deadline || 7 + xf.div_op >= loc.cost)) break;
                    const uint64_t si = S3[i];
                    if (si < 2) continue;
                    const u128 si128 = static_cast<u128>(si);
                    if (j > i + 512 && si128 * S3[j - 512] > X128) {
                        j = static_cast<size_t>(std::upper_bound(S3 + i, S3 + j + 1, static_cast<uint64_t>(X) / si) - S3);
                        if (j > i) --j;
                    } else { while (j > i && si128 * S3[j] > X128) --j; }
                    check_crossing(i, j, OP_MUL, static_cast<i128>(si) * S3[j]);
                    if (allow_v45_rem && j + 1 < N3) check_crossing(i, j + 1, OP_MUL, static_cast<i128>(si) * S3[j + 1]);
                }
            } else if (job.kind == 1) {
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
                        if ((i & 65535ULL) == 0 && (std::chrono::steady_clock::now() >= deadline || 7 + xf.div_op >= loc.cost)) break;
                        const uint64_t want = static_cast<uint64_t>(X) - S3[i];
                        if (j > i + 512 && S3[j - 512] > want) {
                            j = static_cast<size_t>(std::upper_bound(S3 + i, S3 + j + 1, want) - S3);
                            if (j > i) --j;
                        } else { while (j > i && S3[j] > want) --j; }
                        check_crossing(i, j, OP_ADD, static_cast<i128>(S3[i]) + S3[j]);
                        if (allow_v45_rem && j + 1 < N3) check_crossing(i, j + 1, OP_ADD, static_cast<i128>(S3[i]) + S3[j + 1]);
                    }
                }
            } else {
                if (S3[N3 - 1] <= static_cast<uint64_t>(X)) {
                    if (S3[N3 - 1] > S3[0]) check_crossing(N3 - 1, 0, OP_SUB, static_cast<i128>(S3[N3 - 1]) - S3[0]);
                } else {
                    size_t j = static_cast<size_t>(std::lower_bound(S3, S3 + N3, S3[0] + static_cast<uint64_t>(X)) - S3);
                    for (size_t i = 0; i < N3; ++i) {
                        if ((i & 65535ULL) == 0 && (std::chrono::steady_clock::now() >= deadline || 7 + xf.div_op >= loc.cost)) break;
                        i128 want128 = static_cast<i128>(S3[i]) + X;
                        if (want128 > vl128) break;
                        uint64_t want = static_cast<uint64_t>(want128);
                        if (j + 512 < N3 && S3[j + 512] < want) j = static_cast<size_t>(std::lower_bound(S3 + j, S3 + N3, want) - S3);
                        else { while (j < N3 && S3[j] < want) ++j; }
                        if (j < N3) check_crossing(j, i, OP_SUB, static_cast<i128>(S3[j]) - S3[i]);
                        if (allow_v45_rem && j > i + 1) check_crossing(j - 1, i, OP_SUB, static_cast<i128>(S3[j - 1]) - S3[i]);
                        if (j >= N3) break;
                    }
                }
            }
        } else if (job.kind >= 3 && job.kind <= 6) {
            // Strictly Gated 8-op: Exact R_3 op R_4 (+, -, r4-r3, *)
            if (N4 == 0 || loc.cost <= 8) continue;
            auto emit_r3_r4 = [&](size_t i3, size_t j4, uint8_t mid_op, bool r4_first) {
                if (loc.cost <= 8) return;
                ins.clear(); st.clear();
                if (!e2.reconstruct_r4(ws, j4, s0, vl, ins, st)) return;
                e2.emit_r3(S3[i3], R3[i3], s1, ins, st);
                ins.push_back(Instr{mid_op, r4_first ? s0 : s1, r4_first ? s1 : s0, s0});
                i64 a = r4_first ? static_cast<i64>(S4[j4]) : static_cast<i64>(S3[i3]);
                i64 b = r4_first ? static_cast<i64>(S3[i3]) : static_cast<i64>(S4[j4]);
                st.push_back(RepairStep{X, a, b, mid_op});
                try_update(loc, T, eb, true, std::move(ins), std::move(st));
            };
            if (job.kind == 3) {
                // R3 * R4 == X (two-pointer over S3 -> S4!)
                const u128 X128 = static_cast<u128>(X);
                const uint64_t s4max = S4[N4 - 1];
                uint64_t min_s3 = (s4max > 0) ? (static_cast<uint64_t>(X) / s4max) : 0ULL;
                size_t i_start = static_cast<size_t>(std::lower_bound(S3, S3 + N3, min_s3) - S3);
                size_t j = N4 - 1;
                for (size_t i = i_start; i < N3; ++i) {
                    if ((i & 32767ULL) == 0 && (std::chrono::steady_clock::now() >= deadline || loc.cost <= 8)) break;
                    uint64_t s3v = S3[i];
                    if (s3v < 2) continue;
                    if (static_cast<u128>(s3v) > X128) break;
                    if ((X % static_cast<i64>(s3v)) != 0) continue;
                    uint64_t q = static_cast<uint64_t>(X) / s3v;
                    if (j >= 1024 && S4[j - 1024] > q) {
                        j = static_cast<size_t>(std::upper_bound(S4, S4 + j + 1, q) - S4);
                        if (j > 0) --j;
                    } else { while (j > 0 && S4[j] > q) --j; }
                    if (S4[j] == q) emit_r3_r4(i, j, OP_MUL, false);
                }
            } else if (job.kind == 4) {
                // R3 + R4 == X
                const uint64_t s4max = S4[N4 - 1];
                uint64_t min_s3 = (static_cast<uint64_t>(X) > s4max) ? (static_cast<uint64_t>(X) - s4max) : 0ULL;
                size_t i_start = static_cast<size_t>(std::lower_bound(S3, S3 + N3, min_s3) - S3);
                size_t j = static_cast<size_t>(std::upper_bound(S4, S4 + N4, static_cast<uint64_t>(X)) - S4);
                if (j >= N4) j = N4 - 1;
                for (size_t i = i_start; i < N3 && S3[i] < static_cast<uint64_t>(X); ++i) {
                    if ((i & 32767ULL) == 0 && (std::chrono::steady_clock::now() >= deadline || loc.cost <= 8)) break;
                    uint64_t want = static_cast<uint64_t>(X) - S3[i];
                    if (j >= 1024 && S4[j - 1024] > want) {
                        j = static_cast<size_t>(std::upper_bound(S4, S4 + j + 1, want) - S4);
                        if (j > 0) --j;
                    } else { while (j > 0 && S4[j] > want) --j; }
                    if (S4[j] == want) emit_r3_r4(i, j, OP_ADD, false);
                }
            } else if (job.kind == 5) {
                // R4 - R3 == X  => S4[j] == S3[i] + X
                size_t j = static_cast<size_t>(std::lower_bound(S4, S4 + N4, S3[0] + static_cast<uint64_t>(X)) - S4);
                for (size_t i = 0; i < N3 && j < N4; ++i) {
                    if ((i & 32767ULL) == 0 && (std::chrono::steady_clock::now() >= deadline || loc.cost <= 8)) break;
                    i128 want128 = static_cast<i128>(S3[i]) + X;
                    if (want128 > vl128) break;
                    uint64_t want = static_cast<uint64_t>(want128);
                    if (j + 1024 < N4 && S4[j + 1024] < want) j = static_cast<size_t>(std::lower_bound(S4 + j, S4 + N4, want) - S4);
                    else { while (j < N4 && S4[j] < want) ++j; }
                    if (j < N4 && S4[j] == want) emit_r3_r4(i, j, OP_SUB, true);
                }
            } else {
                // R3 - R4 == X  => S4[j] == S3[i] - X
                size_t i_start = static_cast<size_t>(std::upper_bound(S3, S3 + N3, static_cast<uint64_t>(X)) - S3);
                size_t j = 0;
                for (size_t i = i_start; i < N3 && j < N4; ++i) {
                    if ((i & 32767ULL) == 0 && (std::chrono::steady_clock::now() >= deadline || loc.cost <= 8)) break;
                    uint64_t want = S3[i] - static_cast<uint64_t>(X);
                    if (j + 1024 < N4 && S4[j + 1024] < want) j = static_cast<size_t>(std::lower_bound(S4 + j, S4 + N4, want) - S4);
                    else { while (j < N4 && S4[j] < want) ++j; }
                    if (j < N4 && S4[j] == want) emit_r3_r4(i, j, OP_SUB, false);
                }
            }
        } else {
            // Strictly Gated 8-op: Exact Bilinear R_3_a +- v * R_3_b (v in V_45)!
            if (loc.cost <= 8) continue;
            for (const auto& [v_val, v_reg] : bilin_vs) {
                if (std::chrono::steady_clock::now() >= deadline || loc.cost <= 8) break;
                const i128 v128 = static_cast<i128>(v_val);
                // 1) S3[a] + v * S3[b] == X
                size_t a_idx = N3 - 1;
                for (size_t b_idx = 0; b_idx < N3; ++b_idx) {
                    if ((b_idx & 32767ULL) == 0 && (std::chrono::steady_clock::now() >= deadline || loc.cost <= 8)) break;
                    i128 vb = v128 * static_cast<i128>(S3[b_idx]);
                    if (vb >= X) break;
                    uint64_t want = static_cast<uint64_t>(X - static_cast<i64>(vb));
                    if (a_idx >= 1024 && S3[a_idx - 1024] > want) {
                        a_idx = static_cast<size_t>(std::upper_bound(S3, S3 + a_idx + 1, want) - S3);
                        if (a_idx > 0) --a_idx;
                    } else { while (a_idx > 0 && S3[a_idx] > want) --a_idx; }
                    if (S3[a_idx] == want) {
                        ins.clear(); st.clear();
                        e2.emit_r3(S3[b_idx], R3[b_idx], s1, ins, st);
                        ins.push_back(Instr{OP_MUL, s1, v_reg, s1});
                        st.push_back(RepairStep{static_cast<i64>(vb), static_cast<i64>(S3[b_idx]), v_val, OP_MUL});
                        e2.emit_r3(S3[a_idx], R3[a_idx], s0, ins, st);
                        ins.push_back(Instr{OP_ADD, s0, s1, s0});
                        st.push_back(RepairStep{X, static_cast<i64>(S3[a_idx]), static_cast<i64>(vb), OP_ADD});
                        try_update(loc, T, eb, false, std::move(ins), std::move(st));
                        break;
                    }
                }
                if (loc.cost <= 8) break;
                // 2) S3[a] - v * S3[b] == X  => S3[a] == X + v * S3[b]
                a_idx = static_cast<size_t>(std::lower_bound(S3, S3 + N3, static_cast<uint64_t>(X)) - S3);
                for (size_t b_idx = 0; b_idx < N3 && a_idx < N3; ++b_idx) {
                    if ((b_idx & 32767ULL) == 0 && (std::chrono::steady_clock::now() >= deadline || loc.cost <= 8)) break;
                    i128 vb = v128 * static_cast<i128>(S3[b_idx]);
                    if (vb > vl128) break;
                    i128 want128 = static_cast<i128>(X) + vb;
                    if (want128 > vl128) break;
                    uint64_t want = static_cast<uint64_t>(want128);
                    if (a_idx + 1024 < N3 && S3[a_idx + 1024] < want) {
                        a_idx = static_cast<size_t>(std::lower_bound(S3 + a_idx, S3 + N3, want) - S3);
                    } else { while (a_idx < N3 && S3[a_idx] < want) ++a_idx; }
                    if (a_idx < N3 && S3[a_idx] == want) {
                        ins.clear(); st.clear();
                        e2.emit_r3(S3[b_idx], R3[b_idx], s1, ins, st);
                        ins.push_back(Instr{OP_MUL, s1, v_reg, s1});
                        st.push_back(RepairStep{static_cast<i64>(vb), static_cast<i64>(S3[b_idx]), v_val, OP_MUL});
                        e2.emit_r3(S3[a_idx], R3[a_idx], s0, ins, st);
                        ins.push_back(Instr{OP_SUB, s0, s1, s0});
                        st.push_back(RepairStep{X, static_cast<i64>(S3[a_idx]), static_cast<i64>(vb), OP_SUB});
                        try_update(loc, T, eb, false, std::move(ins), std::move(st));
                        break;
                    }
                }
                if (loc.cost <= 8) break;
                // 3) v * S3[b] - S3[a] == X  => S3[a] == v * S3[b] - X
                uint64_t min_b = static_cast<uint64_t>(X / v_val);
                size_t b_start = static_cast<size_t>(std::lower_bound(S3, S3 + N3, min_b) - S3);
                a_idx = 0;
                for (size_t b_idx = b_start; b_idx < N3 && a_idx < N3; ++b_idx) {
                    if ((b_idx & 32767ULL) == 0 && (std::chrono::steady_clock::now() >= deadline || loc.cost <= 8)) break;
                    i128 vb = v128 * static_cast<i128>(S3[b_idx]);
                    if (vb > vl128) break;
                    if (vb <= X) continue;
                    uint64_t want = static_cast<uint64_t>(vb - X);
                    if (a_idx + 1024 < N3 && S3[a_idx + 1024] < want) {
                        a_idx = static_cast<size_t>(std::lower_bound(S3 + a_idx, S3 + N3, want) - S3);
                    } else { while (a_idx < N3 && S3[a_idx] < want) ++a_idx; }
                    if (a_idx < N3 && S3[a_idx] == want) {
                        ins.clear(); st.clear();
                        e2.emit_r3(S3[b_idx], R3[b_idx], s1, ins, st);
                        ins.push_back(Instr{OP_MUL, s1, v_reg, s1});
                        st.push_back(RepairStep{static_cast<i64>(vb), static_cast<i64>(S3[b_idx]), v_val, OP_MUL});
                        e2.emit_r3(S3[a_idx], R3[a_idx], s0, ins, st);
                        ins.push_back(Instr{OP_SUB, s1, s0, s0});
                        st.push_back(RepairStep{X, static_cast<i64>(vb), static_cast<i64>(S3[a_idx]), OP_SUB});
                        try_update(loc, T, eb, false, std::move(ins), std::move(st));
                        break;
                    }
                }
            }
        }
    }

    for (size_t ji = 0; ji < mjobs.size(); ++ji) {
        size_t ti = mjobs[ji].ti;
        if (mres[ji].cost < best_out[ti].cost) best_out[ti] = std::move(mres[ji]);
    }
}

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

    out_prog = p_base;
    for (size_t idx = 0; idx < items.size(); ++idx) {
        i64 T = items[idx].first;
        const auto& steps = items[idx].second;
        if (val_to_reg.count(T)) continue;

        std::array<bool, 64> protect{};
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

        std::unordered_map<i64, uint8_t> local_reg;
        std::vector<uint8_t> free_scratch;
        for (int r = 0; r < R; ++r) if (!protect[r]) free_scratch.push_back(static_cast<uint8_t>(r));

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
            if (local_reg.count(st.a) && last_use[st.a] == static_cast<int>(k)) dst = ri;
            else if (local_reg.count(st.b) && last_use[st.b] == static_cast<int>(k)) dst = rj;
            else {
                for (uint8_t sr : free_scratch) if (scratch_owner[sr] == -1) { dst = sr; break; }
            }
            if (dst == 255) return false;

            out_prog.push_back(Instr{st.op, ri, rj, dst});
            if (local_reg.count(st.a) && last_use[st.a] == static_cast<int>(k)) {
                scratch_owner[ri] = -1; local_reg.erase(st.a);
            }
            if (st.b != st.a && local_reg.count(st.b) && last_use[st.b] == static_cast<int>(k)) {
                scratch_owner[rj] = -1; local_reg.erase(st.b);
            }
            if (st.val == T) {
                regs[dst] = T; def[dst] = true; val_to_reg[T] = dst; scratch_owner[dst] = -1;
            } else if (last_use.count(st.val) && last_use[st.val] > static_cast<int>(k)) {
                local_reg[st.val] = dst; scratch_owner[dst] = st.val;
            } else {
                scratch_owner[dst] = -1;
            }
        }
    }
    return true;
}

// ============================================================================
// 9. Fast V_avail Backward Beam Fallback (Returns Up To K_alt Diverse Chains)
// ============================================================================

static inline int min_bit_gap_hub(i64 T, i64 h) {
    if (h <= 0) return 64;
    if (T == h) return 0;
    i64 diff = (T > h) ? (T - h) : (h - T);
    int g = bitlen64(diff);
    if (h >= 2 && T > h) {
        i64 q = T / h;
        i64 r0 = T - q * h;
        i64 r1 = h - r0;
        int gm = bitlen64(q) + bitlen64(std::min(r0, r1));
        if (gm < g) g = gm;
    } else if (T >= 2 && h > T) {
        i64 q = h / T;
        i64 r0 = h - q * T;
        i64 r1 = T - r0;
        int gm = bitlen64(q) + bitlen64(std::min(r0, r1)) + 2;
        if (gm < g) g = gm;
    }
    return g;
}

static bool fast_beam_repair_target_multi(const Puzzle& p, const std::vector<DagNode>& d_base,
                                          i64 T, int budget, int beam_w, int max_alts,
                                          std::chrono::steady_clock::time_point deadline,
                                          std::vector<std::vector<RepairStep>>& out_chains,
                                          double bit_div = 5.4, u64 score_jitter_seed = 0ULL,
                                          const std::vector<i64>* peer_targets = nullptr) {
    out_chains.clear();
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
    if (base_set.count(T)) {
        out_chains.push_back({});
        return true;
    }
    if (budget <= 0) return false;

    std::sort(avail.begin(), avail.end());
    const size_t nv = avail.size();

    std::vector<i64> v_sub;
    v_sub.reserve(96);
    if (nv <= 96) {
        v_sub = avail;
    } else {
        for (size_t i = 0; i < 48; ++i) v_sub.push_back(avail[i]);
        for (size_t i = 0; i < 48; ++i) v_sub.push_back(avail[48 + (i * (nv - 48)) / 48]);
    }
    std::unordered_map<i64, std::tuple<i64, i64, uint8_t>> r1_map;
    r1_map.reserve(v_sub.size() * v_sub.size() + 32);
    auto add_r1 = [&](i64 val, i64 a, i64 b, uint8_t op) {
        if (!base_set.count(val) && r1_map.find(val) == r1_map.end()) r1_map[val] = {a, b, op};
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

    if (auto it = r1_map.find(T); it != r1_map.end()) {
        auto [a, b, op] = it->second;
        out_chains.push_back({RepairStep{T, a, b, op}});
        return true;
    }
    if (budget == 1) return false;

    struct BNode {
        i64 val; int g; int parent; i64 aux; uint8_t op; uint8_t rev; double f;
    };
    std::vector<BNode> pool;
    pool.reserve(static_cast<size_t>(beam_w) * 14);
    pool.push_back(BNode{T, 0, -1, 0, 0, 0, static_cast<double>(bitlen64(T)) / 5.5});

    std::unordered_map<i64, int> best_g;
    best_g.reserve(static_cast<size_t>(beam_w) * 16);
    best_g[T] = 0;

    std::vector<int> frontier = {0};
    int best_cost = budget + 1;

    auto add_chain = [&](std::vector<RepairStep>&& clean) {
        int c = static_cast<int>(clean.size());
        if (c > budget) return;
        if (c < best_cost) best_cost = c;
        if (c > best_cost + 1) return;
        for (const auto& ex : out_chains) {
            if (ex.size() == clean.size()) {
                bool same = true;
                for (size_t k = 0; k < clean.size(); ++k) {
                    if (ex[k].val != clean[k].val) { same = false; break; }
                }
                if (same) return;
            }
        }
        out_chains.push_back(std::move(clean));
        std::sort(out_chains.begin(), out_chains.end(),
                  [](const auto& a, const auto& b) { return a.size() < b.size(); });
        if (static_cast<int>(out_chains.size()) > max_alts) {
            out_chains.resize(static_cast<size_t>(max_alts));
        }
    };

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
        if (c <= budget) add_chain(std::move(clean));
    };

    for (int depth = 0; depth < budget && !frontier.empty(); ++depth) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        if (depth >= best_cost + (max_alts > 1 ? 1 : 0)) break;

        std::vector<int> next_f;
        next_f.reserve(static_cast<size_t>(beam_w) * 4);
        const int lim_cost = std::min(budget, best_cost + (max_alts > 1 ? 1 : 0));

        auto push = [&](i64 nv_val, int ng, int par, i64 aux, uint8_t op, uint8_t rev) {
            if (nv_val < 1 || nv_val > vl || ng > lim_cost) return;
            if (base_set.count(nv_val)) {
                int nid = static_cast<int>(pool.size());
                pool.push_back(BNode{nv_val, ng, par, aux, op, rev, 0.0});
                reconstruct(nid, {});
                return;
            }
            if (ng + 1 <= lim_cost) {
                if (auto it = r1_map.find(nv_val); it != r1_map.end()) {
                    auto [a, b, r1op] = it->second;
                    int nid = static_cast<int>(pool.size());
                    pool.push_back(BNode{nv_val, ng, par, aux, op, rev, 0.0});
                    reconstruct(nid, {RepairStep{nv_val, a, b, r1op}});
                    return;
                }
            }
            if (ng + 1 >= lim_cost) return;
            auto it = best_g.find(nv_val);
            if (it != best_g.end() && it->second <= ng) return;
            best_g[nv_val] = ng;
            double f = static_cast<double>(ng) + static_cast<double>(bitlen64(nv_val)) / bit_div;
            if (score_jitter_seed != 0ULL) {
                f += static_cast<double>(splitmix64(static_cast<u64>(nv_val) ^ score_jitter_seed) & 0xFFULL) * 0.0025;
            }
            if (peer_targets != nullptr && !peer_targets->empty() && nv_val >= 4) {
                int best_pg = 64;
                for (i64 pt : *peer_targets) {
                    int pg = min_bit_gap_hub(pt, nv_val);
                    if (pg < best_pg) best_pg = pg;
                }
                if (best_pg <= 14) f -= 0.30;
                else if (best_pg <= 20) f -= 0.12;
            }
            int nid = static_cast<int>(pool.size());
            pool.push_back(BNode{nv_val, ng, par, aux, op, rev, f});
            next_f.push_back(nid);
        };

        for (size_t fi = 0; fi < frontier.size(); ++fi) {
            int bidx = frontier[fi];
            const i64 x = pool[bidx].val;
            const int g = pool[bidx].g;
            if (g + 1 > lim_cost) continue;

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
            for (size_t vi = 0; vi < nv; ++vi) {
                i64 u = avail[vi];
                if (u < 2) continue;
                if ((x % u) == 0) push(x / u, g + 1, bidx, u, OP_MUL, 0);
                if (u <= 16 && fi < 64 && static_cast<i128>(x) * u <= vl128) push(x * u, g + 1, bidx, u, OP_DIV, 0);
                if (vi < 32 && x > u) push(x - u, g + 1, bidx, u, OP_ADD, 0);
                if (vi < 32 && static_cast<i128>(x) + u <= vl128) push(x + u, g + 1, bidx, u, OP_SUB, 0);
                if (u >= 3 && u < x && g + 2 <= lim_cost) {
                    i64 q0 = x / u, r0 = x - q0 * u;
                    if (r0 > 0 && base_set.count(r0)) {
                        int nid = static_cast<int>(pool.size());
                        pool.push_back(BNode{x - r0, g + 1, bidx, r0, OP_ADD, 0, 0.0});
                        push(q0, g + 2, nid, u, OP_MUL, 0);
                    }
                    i64 q1 = q0 + 1, r1 = u - r0;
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
    return !out_chains.empty();
}

static bool fast_beam_repair_target(const Puzzle& p, const std::vector<DagNode>& d_base,
                                    i64 T, int budget, int beam_w,
                                    std::chrono::steady_clock::time_point deadline,
                                    std::vector<RepairStep>& out_steps) {
    std::vector<std::vector<RepairStep>> alts;
    if (fast_beam_repair_target_multi(p, d_base, T, budget, beam_w, 1, deadline, alts) && !alts.empty()) {
        out_steps = std::move(alts[0]);
        return true;
    }
    out_steps.clear();
    return false;
}

// ============================================================================
// 10. Joint `fan=2` & `fan=3-4` Cluster Ruin (Step 2A) + Multi-Target
//     Common-Stem & Hub Injection (Step 2B)
// ============================================================================

struct FanCluster {
    u64 mask = 0ULL;
    std::vector<int> target_indices;
    int shared_strict_ops = 0;   // nodes with reach_mask == mask (or fan>=2 subset of mask)
    int cluster_excl_ops = 0;    // total ops freed if this cluster is removed together!
    int affinity_bonus = 0;      // small tie-break bonus for strong algebraic-affinity pairs
};

static std::vector<FanCluster> enumerate_fan234_clusters(const DagInfo& info, FastRng& rng, bool jitter) {
    std::vector<FanCluster> clusters;
    if (!info.use_u64 || info.targets.size() < 2) return clusters;

    // Group non-sv nodes by exact reach_mask for popcount in {2, 3, 4}
    std::unordered_map<u64, int> exact_mask_cnt;
    exact_mask_cnt.reserve(static_cast<size_t>(info.N) * 2 + 16);
    for (int u = info.n_sv; u < info.N; ++u) {
        u64 m = info.reach_u64[u];
        int pc = info.node_aff_count[u];
        if (pc >= 2 && pc <= 4) ++exact_mask_cnt[m];
    }

    auto close_mask_downstream = [&](u64 m) -> u64 {
        u64 closed = m;
        for (size_t k = 0; k < info.targets.size(); ++k) {
            if ((closed >> k) & 1ULL) {
                int nd = info.tnode[k];
                if (nd >= 0) closed |= info.reach_u64[nd];
            }
        }
        return closed;
    };

    std::unordered_set<u64> cand_masks;
    cand_masks.reserve(exact_mask_cnt.size() * 2 + 64);
    std::unordered_set<u64> merged4_only_masks;

    std::vector<std::pair<int, u64>> fan23_masks;
    for (const auto& [m, cnt] : exact_mask_cnt) {
        int pc = popcount64(m);
        if (cnt >= 1) {
            u64 closed = close_mask_downstream(m);
            int cpc = popcount64(closed);
            if (cpc >= 2 && cpc <= 4) cand_masks.insert(closed);
        }
        if ((pc == 2 || pc == 3) && cnt >= 1) fan23_masks.push_back({cnt, m});
    }

    // Combine overlapping top fan=2 and fan=3 masks into 3-target and 4-target merged clusters!
    std::sort(fan23_masks.begin(), fan23_masks.end(), std::greater<>());
    const size_t f23_lim = std::min<size_t>(fan23_masks.size(), 32);
    for (size_t i = 0; i < f23_lim; ++i) {
        for (size_t j = i + 1; j < f23_lim; ++j) {
            u64 m1 = fan23_masks[i].second, m2 = fan23_masks[j].second;
            if ((m1 & m2) == 0ULL) continue;
            u64 comb = m1 | m2;
            int pc = popcount64(comb);
            if (pc != 3 && pc != 4) continue;
            u64 closed = close_mask_downstream(comb);
            int cpc = popcount64(closed);
            if (cpc == 3 || cpc == 4) {
                if (cpc == 4 && !cand_masks.count(closed)) merged4_only_masks.insert(closed);
                cand_masks.insert(closed);
            }
        }
    }

    std::unordered_set<u64> accepted_masks;
    accepted_masks.reserve(cand_masks.size() * 2 + 32);

    for (u64 m : cand_masks) {
        int shared_cnt = 0;
        int total_excl = 0;
        for (int u = info.n_sv; u < info.N; ++u) {
            u64 ru = info.reach_u64[u];
            if (ru != 0ULL && (ru & ~m) == 0ULL) {
                ++total_excl;
                if (info.node_aff_count[u] >= 2) ++shared_cnt;
            }
        }
        const int pc = popcount64(m);
        bool keep = false;
        if (shared_cnt >= 2) {
            if (pc == 4 && merged4_only_masks.count(m)) {
                keep = (total_excl >= 10);
            } else {
                keep = (total_excl >= 4);
            }
        } else if (shared_cnt == 1) {
            // Heavy Single-Hub Clusters!
            if (pc == 2 && total_excl >= 7) keep = true;
            else if ((pc == 3 || pc == 4) && total_excl >= 10) keep = true;
        }
        if (!keep) continue;

        FanCluster fc;
        fc.mask = m;
        fc.shared_strict_ops = shared_cnt;
        fc.cluster_excl_ops = total_excl;
        fc.affinity_bonus = 0;
        for (size_t k = 0; k < info.targets.size(); ++k) {
            if ((m >> k) & 1ULL) fc.target_indices.push_back(static_cast<int>(k));
        }
        if (fc.target_indices.size() >= 2 && fc.target_indices.size() <= 4) {
            accepted_masks.insert(m);
            clusters.push_back(std::move(fc));
        }
    }

    // Algebraic-Affinity Virtual Pairs (up to 8 top pairs per round, even when shared_cnt == 0!)
    struct VirtualPairCand {
        FanCluster fc;
        int strength = 0;
    };
    std::vector<VirtualPairCand> vpairs;
    const size_t NT = info.targets.size();
    for (size_t i = 0; i < NT; ++i) {
        if (info.tnode[i] < info.n_sv) continue;
        for (size_t j = i + 1; j < NT; ++j) {
            if (info.tnode[j] < info.n_sv) continue;
            if (info.excl_cost[i] + info.excl_cost[j] < 7) continue;

            u64 raw_m = (1ULL << i) | (1ULL << j);
            u64 closed = close_mask_downstream(raw_m);
            int cpc = popcount64(closed);
            if (cpc < 2 || cpc > 4 || accepted_masks.count(closed)) continue;

            i64 ti = info.targets[i], tj = info.targets[j];
            if (ti == tj) continue;
            i64 lo = std::min(ti, tj), hi = std::max(ti, tj);
            int max_bl = std::max(bitlen64(lo), bitlen64(hi));
            int diff_bl = bitlen64(hi - lo);

            int strength = 0;
            // Criterion 1: close bit-length difference
            if (max_bl >= 12 && diff_bl <= max_bl - 10) {
                strength = std::max(strength, (max_bl - diff_bl) * 4);
            }
            // Criterion 2: strong common factor gcd(T_i, T_j) >= 128
            i64 g = gcd_i64(lo, hi);
            if (g >= 128) {
                strength = std::max(strength, bitlen64(g) * 5);
            }
            // Criterion 3: near-multiple |T_j - q * T_i| <= 2^18 for 2 <= q <= 64
            if (lo >= 2 && hi >= 2 * lo) {
                i128 q_est = (static_cast<i128>(hi) + static_cast<i128>(lo / 2)) / static_cast<i128>(lo);
                if (q_est >= 2 && q_est <= 64) {
                    i128 prod = q_est * static_cast<i128>(lo);
                    i128 rem = (static_cast<i128>(hi) >= prod) ? (static_cast<i128>(hi) - prod)
                                                               : (prod - static_cast<i128>(hi));
                    if (rem <= (1LL << 18)) {
                        int rem_bl = (rem == 0) ? 0 : bitlen64(static_cast<i64>(rem));
                        strength = std::max(strength, (24 - rem_bl) * 4);
                    }
                }
            }
            if (strength <= 0) continue;

            int shared_cnt = 0, total_excl = 0;
            for (int u = info.n_sv; u < info.N; ++u) {
                u64 ru = info.reach_u64[u];
                if (ru != 0ULL && (ru & ~closed) == 0ULL) {
                    ++total_excl;
                    if (info.node_aff_count[u] >= 2) ++shared_cnt;
                }
            }
            if (total_excl < 7) continue;

            FanCluster fc;
            fc.mask = closed;
            fc.shared_strict_ops = shared_cnt;
            fc.cluster_excl_ops = total_excl;
            fc.affinity_bonus = std::min(6, 2 + strength / 20);
            for (size_t k = 0; k < NT; ++k) {
                if ((closed >> k) & 1ULL) fc.target_indices.push_back(static_cast<int>(k));
            }
            if (fc.target_indices.size() >= 2 && fc.target_indices.size() <= 4) {
                vpairs.push_back(VirtualPairCand{std::move(fc), strength + total_excl * 6});
            }
        }
    }
    if (!vpairs.empty()) {
        std::sort(vpairs.begin(), vpairs.end(), [](const VirtualPairCand& a, const VirtualPairCand& b) {
            if (a.strength != b.strength) return a.strength > b.strength;
            return a.fc.mask < b.fc.mask;
        });
        size_t added_vp = 0;
        for (auto& vp : vpairs) {
            if (added_vp >= 8) break;
            if (!accepted_masks.insert(vp.fc.mask).second) continue;
            clusters.push_back(std::move(vp.fc));
            ++added_vp;
        }
    }

    // Rank clusters cleanly by cluster_excl_ops + shared_strict_ops + small deterministic jitter
    std::vector<int> jit(clusters.size(), 0);
    if (jitter) {
        for (size_t i = 0; i < clusters.size(); ++i) jit[i] = rng.randint(0, 3);
    }
    std::vector<size_t> idx(clusters.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
        int sa = clusters[a].cluster_excl_ops * 8 + clusters[a].shared_strict_ops * 3 +
                 clusters[a].affinity_bonus + jit[a];
        int sb = clusters[b].cluster_excl_ops * 8 + clusters[b].shared_strict_ops * 3 +
                 clusters[b].affinity_bonus + jit[b];
        if (sa != sb) return sa > sb;
        return clusters[a].mask < clusters[b].mask;
    });

    std::vector<FanCluster> ranked;
    ranked.reserve(clusters.size());
    for (size_t i : idx) ranked.push_back(std::move(clusters[i]));
    return ranked;
}

// Compact fast R1/R2 lookup table over V_avail (<= 96 nodes) for Cluster Ruin & Hub Injection (< 5 ms!)
struct CompactClusterR2 {
    std::vector<i64> v_vals;
    std::unordered_set<i64> base_set;
    std::vector<i64> r1_vals;
    std::vector<std::tuple<i64, i64, uint8_t>> r1_recs;
    std::unordered_map<i64, uint32_t> r1_map;
    std::vector<i64> r2_vals;
    std::vector<std::tuple<uint32_t, i64, uint8_t, uint8_t>> r2_recs;  // (r1_idx, v, op, ord)
    std::unordered_map<i64, uint32_t> r2_map;

    void build(const std::vector<DagNode>& d_base, i64 vl, size_t max_r2_entries = 120000) {
        v_vals.clear(); base_set.clear();
        r1_vals.clear(); r1_recs.clear(); r1_map.clear();
        r2_vals.clear(); r2_recs.clear(); r2_map.clear();

        base_set.reserve(d_base.size() * 2 + 16);
        std::vector<i64> all_v;
        all_v.reserve(d_base.size());
        for (const auto& dn : d_base) {
            i64 v = static_cast<i64>(dn.val);
            if (base_set.insert(v).second) all_v.push_back(v);
        }
        std::sort(all_v.begin(), all_v.end());
        if (all_v.size() <= 72) {
            v_vals = all_v;
        } else {
            v_vals.reserve(72);
            for (size_t i = 0; i < 40; ++i) v_vals.push_back(all_v[i]);
            for (size_t i = 0; i < 32; ++i) v_vals.push_back(all_v[40 + (i * (all_v.size() - 40)) / 32]);
        }

        const size_t nv = v_vals.size();
        r1_map.reserve(nv * nv * 2 + 32);
        auto add_r1 = [&](i64 val, i64 a, i64 b, uint8_t op) {
            if (base_set.count(val) || r1_map.count(val)) return;
            uint32_t id = static_cast<uint32_t>(r1_vals.size());
            r1_vals.push_back(val);
            r1_recs.emplace_back(a, b, op);
            r1_map[val] = id;
        };
        for (size_t i = 0; i < nv; ++i) {
            i64 a = v_vals[i], out = 0;
            if (eval_op_safe(OP_ADD, a, a, vl, out)) add_r1(out, a, a, OP_ADD);
            if (a > 1 && eval_op_safe(OP_MUL, a, a, vl, out)) add_r1(out, a, a, OP_MUL);
            if (a > 1) add_r1(1, a, a, OP_DIV);
            for (size_t j = i + 1; j < nv; ++j) {
                i64 b = v_vals[j];
                if (eval_op_safe(OP_ADD, a, b, vl, out)) add_r1(out, a, b, OP_ADD);
                if (a > 1 && b > 1 && eval_op_safe(OP_MUL, a, b, vl, out)) add_r1(out, a, b, OP_MUL);
                if (a > b) add_r1(a - b, a, b, OP_SUB);
                else if (b > a) add_r1(b - a, b, a, OP_SUB);
                if (b > 1 && (a % b) == 0) add_r1(a / b, a, b, OP_DIV);
                if (a > 1 && (b % a) == 0) add_r1(b / a, b, a, OP_DIV);
            }
        }

        const size_t nr1_use = std::min<size_t>(r1_vals.size(), 2500);
        const size_t nv_r2 = std::min<size_t>(nv, 40);
        r2_map.reserve(std::min<size_t>(max_r2_entries, nr1_use * nv_r2 * 2) + 32);
        auto add_r2 = [&](i64 val, uint32_t r1i, i64 b, uint8_t op, uint8_t ord) {
            if (r2_vals.size() >= max_r2_entries) return;
            if (base_set.count(val) || r1_map.count(val) || r2_map.count(val)) return;
            uint32_t id = static_cast<uint32_t>(r2_vals.size());
            r2_vals.push_back(val);
            r2_recs.emplace_back(r1i, b, op, ord);
            r2_map[val] = id;
        };
        const i128 vl128 = static_cast<i128>(vl);
        for (size_t ri = 0; ri < nr1_use && r2_vals.size() < max_r2_entries; ++ri) {
            size_t r1_idx = (nr1_use == r1_vals.size()) ? ri : ((ri * r1_vals.size()) / nr1_use);
            i64 a = r1_vals[r1_idx];
            uint32_t r1u = static_cast<uint32_t>(r1_idx);
            for (size_t vi = 0; vi < nv_r2 && r2_vals.size() < max_r2_entries; ++vi) {
                i64 b = v_vals[vi];
                if (static_cast<i128>(a) + b <= vl128) add_r2(a + b, r1u, b, OP_ADD, 0);
                if (a > b) add_r2(a - b, r1u, b, OP_SUB, 0);
                else if (b > a) add_r2(b - a, r1u, b, OP_SUB, 1);
                if (a > 1 && b > 1) {
                    if (static_cast<i128>(a) * b <= vl128) add_r2(a * b, r1u, b, OP_MUL, 0);
                    if ((a % b) == 0) add_r2(a / b, r1u, b, OP_DIV, 0);
                    if ((b % a) == 0) add_r2(b / a, r1u, b, OP_DIV, 1);
                }
            }
        }
    }

    int lookup_steps(i64 x, std::vector<RepairStep>& out) const {
        out.clear();
        if (base_set.count(x)) return 0;
        if (auto it = r1_map.find(x); it != r1_map.end()) {
            auto [a, b, op] = r1_recs[it->second];
            out.push_back(RepairStep{x, a, b, op});
            return 1;
        }
        if (auto it = r2_map.find(x); it != r2_map.end()) {
            auto [r1i, b, op, ord] = r2_recs[it->second];
            auto [a1, b1, op1] = r1_recs[r1i];
            i64 r1v = r1_vals[r1i];
            out.push_back(RepairStep{r1v, a1, b1, op1});
            if (ord == 0) out.push_back(RepairStep{x, r1v, b, op});
            else out.push_back(RepairStep{x, b, r1v, op});
            return 2;
        }
        return INF_INT;
    }
};

// Upgrade 3A: Fast O(1)-lookup Incremental 2-Op New-Node Bridge anchored on N_new!
// Checks:
//   1. Affine congruence from x in N_new: q = round(T / x), r = |T - q*x| (1-op or 2-op via cur_vals / cr2.r1)
//   2. Symmetric (R_1(d_base) op x -> T) in O(|N_new|)
//   3. General 2-op bridge u = x op_1 b (x in N_new, b in top <= 64 active d_base U N_new),
//      then T = u op_2 z or z op_2 u for ANY z in cur_vals (all 6 directed ops, __int128 safe)!
static int probe_2op_new_node_bridge(const std::vector<DagNode>& d_cand,
                                     size_t base_sz,
                                     const std::unordered_set<i64>& cur_vals,
                                     const CompactClusterR2& cr2,
                                     i64 T, i64 vl,
                                     std::vector<RepairStep>& out_steps) {
    out_steps.clear();
    if (d_cand.size() <= base_sz) return INF_INT;
    const i128 vl128 = static_cast<i128>(vl);

    // Collect newly added non-base values N_new (deduped)
    std::vector<i64> n_new;
    n_new.reserve(d_cand.size() - base_sz);
    std::unordered_set<i64> seen_new;
    seen_new.reserve((d_cand.size() - base_sz) * 2 + 8);
    for (size_t u = base_sz; u < d_cand.size(); ++u) {
        i64 x = static_cast<i64>(d_cand[u].val);
        if (seen_new.insert(x).second) n_new.push_back(x);
    }
    if (n_new.empty()) return INF_INT;

    auto try_raw = [&](const std::vector<RepairStep>& raw) -> int {
        std::vector<RepairStep> cln;
        int c = finalize_and_verify_chain(cur_vals, T, vl, raw, cln);
        if (c <= 2) {
            out_steps = std::move(cln);
            return c;
        }
        return INF_INT;
    };

    int best_c = INF_INT;
    std::vector<RepairStep> best_st;

    // 1. 2-op affine congruence from x in N_new + symmetric (R_1(d_base) op x -> T)
    for (i64 x : n_new) {
        if (x >= 2) {
            i64 q0 = T / x;
            for (i64 q : {q0, q0 + 1}) {
                if (q < 1) continue;
                i128 p128 = static_cast<i128>(q) * static_cast<i128>(x);
                if (p128 < 1 || p128 > vl128) continue;
                i64 pv = static_cast<i64>(p128);
                i64 r = (T >= pv) ? (T - pv) : (pv - T);
                if (q == 1) {
                    if (r == 0) continue;
                    if (cur_vals.count(r)) {
                        int c = try_raw({RepairStep{T, x, r, (T > x) ? OP_ADD : OP_SUB}});
                        if (c < best_c) { best_c = c; best_st = out_steps; if (best_c == 1) return 1; }
                    } else if (auto it = cr2.r1_map.find(r); it != cr2.r1_map.end() && best_c > 2) {
                        auto [ra, rb, rop] = cr2.r1_recs[it->second];
                        int c = try_raw({RepairStep{r, ra, rb, rop}, RepairStep{T, x, r, (T > x) ? OP_ADD : OP_SUB}});
                        if (c < best_c) { best_c = c; best_st = out_steps; }
                    }
                } else {
                    if (r == 0) {
                        if (cur_vals.count(q)) {
                            int c = try_raw({RepairStep{T, x, q, OP_MUL}});
                            if (c < best_c) { best_c = c; best_st = out_steps; if (best_c == 1) return 1; }
                        } else if (auto it = cr2.r1_map.find(q); it != cr2.r1_map.end() && best_c > 2) {
                            auto [ra, rb, rop] = cr2.r1_recs[it->second];
                            int c = try_raw({RepairStep{q, ra, rb, rop}, RepairStep{T, x, q, OP_MUL}});
                            if (c < best_c) { best_c = c; best_st = out_steps; }
                        }
                    } else if (best_c > 2 && cur_vals.count(q) && cur_vals.count(r)) {
                        int c = try_raw({RepairStep{pv, x, q, OP_MUL},
                                         RepairStep{T, pv, r, (T > pv) ? OP_ADD : OP_SUB}});
                        if (c < best_c) { best_c = c; best_st = out_steps; }
                    }
                }
            }
        }
        // Symmetric O(1) check: T = r1 op x or x op r1 (r1 in cr2.r1_map)
        if (best_c > 2) {
            auto try_r1_with_x = [&](i64 need_r1, i64 a, i64 b, uint8_t op) {
                if (best_c <= 2 || need_r1 < 1 || need_r1 > vl) return;
                auto it = cr2.r1_map.find(need_r1);
                if (it == cr2.r1_map.end()) return;
                auto [ra, rb, rop] = cr2.r1_recs[it->second];
                int c = try_raw({RepairStep{need_r1, ra, rb, rop}, RepairStep{T, a, b, op}});
                if (c < best_c) { best_c = c; best_st = out_steps; }
            };
            if (T > x) try_r1_with_x(T - x, x, T - x, OP_ADD);
            if (x > T) try_r1_with_x(x - T, x, x - T, OP_SUB);
            if (static_cast<i128>(T) + x <= vl128) try_r1_with_x(T + x, T + x, x, OP_SUB);
            if (x > 1 && (T % x) == 0) try_r1_with_x(T / x, x, T / x, OP_MUL);
            if (x > T && (x % T) == 0) try_r1_with_x(x / T, x, x / T, OP_DIV);
            if (x > 1 && static_cast<i128>(T) * x <= vl128) try_r1_with_x(T * x, T * x, x, OP_DIV);
        }
    }
    if (best_c <= 2) {
        out_steps = std::move(best_st);
        return best_c;
    }

    // 2. General 2-op bridge: u = x op_1 b (x in N_new, b in top <= 64 active base values U N_new),
    //    then T = u op_2 z or z op_2 u for ANY z in cur_vals!
    std::vector<i64> b_list;
    b_list.reserve(64 + n_new.size());
    std::unordered_set<i64> b_seen;
    b_seen.reserve((64 + n_new.size()) * 2 + 8);
    const size_t base_take = std::min<size_t>(cr2.v_vals.size(), 64);
    for (size_t i = 0; i < base_take; ++i) {
        size_t idx = (base_take == cr2.v_vals.size()) ? i : ((i * cr2.v_vals.size()) / base_take);
        i64 bv = cr2.v_vals[idx];
        if (b_seen.insert(bv).second) b_list.push_back(bv);
    }
    for (i64 xv : n_new) {
        if (b_seen.insert(xv).second) b_list.push_back(xv);
    }

    auto check_u = [&](i64 u, i64 a1, i64 b1, uint8_t op1) -> bool {
        if (u < 1 || u > vl || u == T || cur_vals.count(u)) return false;
        // 6 directed op_2 forms against cur_vals in O(1):
        if (T > u && cur_vals.count(T - u)) {
            if (try_raw({RepairStep{u, a1, b1, op1}, RepairStep{T, u, T - u, OP_ADD}}) <= 2) return true;
        }
        if (u > T && cur_vals.count(u - T)) {
            if (try_raw({RepairStep{u, a1, b1, op1}, RepairStep{T, u, u - T, OP_SUB}}) <= 2) return true;
        }
        if (static_cast<i128>(T) + u <= vl128 && cur_vals.count(T + u)) {
            if (try_raw({RepairStep{u, a1, b1, op1}, RepairStep{T, T + u, u, OP_SUB}}) <= 2) return true;
        }
        if (u > 1 && (T % u) == 0 && cur_vals.count(T / u)) {
            if (try_raw({RepairStep{u, a1, b1, op1}, RepairStep{T, u, T / u, OP_MUL}}) <= 2) return true;
        }
        if (u > T && (u % T) == 0 && cur_vals.count(u / T)) {
            if (try_raw({RepairStep{u, a1, b1, op1}, RepairStep{T, u, u / T, OP_DIV}}) <= 2) return true;
        }
        if (u > 1 && static_cast<i128>(T) * u <= vl128 && cur_vals.count(T * u)) {
            if (try_raw({RepairStep{u, a1, b1, op1}, RepairStep{T, T * u, u, OP_DIV}}) <= 2) return true;
        }
        return false;
    };

    for (i64 x : n_new) {
        for (i64 b : b_list) {
            i128 s = static_cast<i128>(x) + static_cast<i128>(b);
            if (s <= vl128 && check_u(static_cast<i64>(s), x, b, OP_ADD)) return static_cast<int>(out_steps.size());
            if (x > b && check_u(x - b, x, b, OP_SUB)) return static_cast<int>(out_steps.size());
            if (b > x && check_u(b - x, b, x, OP_SUB)) return static_cast<int>(out_steps.size());
            if (x > 1 && b > 1) {
                i128 m = static_cast<i128>(x) * static_cast<i128>(b);
                if (m <= vl128 && check_u(static_cast<i64>(m), x, b, OP_MUL)) return static_cast<int>(out_steps.size());
                if ((x % b) == 0 && check_u(x / b, x, b, OP_DIV)) return static_cast<int>(out_steps.size());
                if ((b % x) == 0 && check_u(b / x, b, x, OP_DIV)) return static_cast<int>(out_steps.size());
            }
        }
    }

    out_steps.clear();
    return INF_INT;
}

// ============================================================================
// 11. Main GB-Scale Optimization Loop + Telemetry + Basin Archive Export
// ============================================================================

struct MmgbOutcome {
    std::vector<Instr> program;
    int old_len = 0;
    int new_len = 0;
    int win_leaf_r3 = 0;
    int win_r4_hit = 0;
    int win_cluster_fan2 = 0;
    int win_hub_inject = 0;
    int win_anchor_or_remat = 0;
    int win_core_1exit = 0;
    int win_bal_r2r2 = 0;
    int cluster_bridge_hits = 0;
    size_t max_r3_entries = 0;
    size_t max_r4_entries = 0;
    size_t max_e1_r3_entries = 0;
    double peak_ram_mb = 0.0;
    std::vector<ArchivedBasin> archived_basins;
};

static MmgbOutcome optimize_massive_mitm_gb(const Puzzle& p,
                                            const std::vector<Instr>& input_prog,
                                            const MmgbOpts& opts,
                                            SharedGbWorkspace& ws,
                                            int num_threads) {
    MmgbOutcome out;
    out.program = input_prog;
    out.old_len = static_cast<int>(input_prog.size());
    out.new_len = out.old_len;

    const auto start_tp = std::chrono::steady_clock::now();
    const auto hard_deadline =
        start_tp + std::chrono::milliseconds(static_cast<int64_t>(opts.time_per_puzzle * 1000.0));

    std::vector<Instr> P_best = input_prog;
    if (!verify_program_exact(p, P_best)) {
        out.peak_ram_mb = get_process_peak_ram_mb();
        return out;
    }
    std::vector<Instr> P_work = P_best;

    BasinArchiveCollector archive;
    FastRng rng(splitmix64(opts.seed ^ hash_puzzle_u64(p)));

    auto hash_prog_vals = [&](const std::vector<Instr>& prog) -> u64 {
        auto vals = extract_sorted_non_target_vals(p, prog);
        u64 h = splitmix64(static_cast<u64>(vals.size()) ^ 0xA5A5A5A5A5A5A5A5ULL);
        for (uint64_t v : vals) h = splitmix64(h ^ splitmix64(v));
        return h;
    };

    std::unordered_set<u64> visited_work_hashes;
    u64 cur_work_hash = hash_prog_vals(P_work);
    visited_work_hashes.insert(cur_work_hash);
    u64 last_core_work_hash = 0ULL;

    // Cache non-start values of P_best for O(|pr|) fast diversity pre-check during archiving
    std::unordered_set<uint64_t> best_non_start_set;
    int best_peak_live = 48;
    int best_steps_at_R = 0;
    auto refresh_best_non_start_set = [&]() {
        best_non_start_set.clear();
        auto vals = extract_sorted_non_target_vals(p, P_best);
        best_non_start_set.reserve(vals.size() * 2 + 16);
        for (uint64_t v : vals) best_non_start_set.insert(v);
        for (i64 t : p.targets) best_non_start_set.insert(static_cast<uint64_t>(t));
        compute_prog_pressure(p, P_best, best_peak_live, best_steps_at_R);
    };
    refresh_best_non_start_set();

    // Helper: try committing a compiled program with exact __int128 verification & telemetry
    auto try_commit_prog = [&](const std::vector<Instr>& cand, const std::string& tag,
                               bool is_anchor_or_remat = false, int pk_hint = 48) -> bool {
        if (!verify_program_exact(p, cand)) return false;
        std::vector<Instr> polished = post_cse_dce_program(p, cand);
        const std::vector<Instr>& best_c =
            (polished.size() < cand.size() && verify_program_exact(p, polished)) ? polished : cand;

        int pk_c = pk_hint, atR_c = 0;
        compute_prog_pressure(p, best_c, pk_c, atR_c);
        if (!opts.export_basins_path.empty() &&
            static_cast<int>(best_c.size()) <= static_cast<int>(P_best.size()) + 4) {
            archive.submit_program(p, best_c, tag, static_cast<int>(P_best.size()), pk_c, atR_c);
        }
        if (best_c.size() >= P_best.size()) return false;
        P_best = best_c;
        P_work = best_c;
        cur_work_hash = hash_prog_vals(P_work);
        visited_work_hashes.insert(cur_work_hash);
        refresh_best_non_start_set();
        if (tag == "leaf_r3") ++out.win_leaf_r3;
        else if (tag == "r4_hit") ++out.win_r4_hit;
        else if (tag == "cluster_fan2") ++out.win_cluster_fan2;
        else if (tag == "hub_inject") ++out.win_hub_inject;
        else if (tag == "core_1exit") ++out.win_core_1exit;
        else if (tag == "bal_r2r2") ++out.win_bal_r2r2;
        if (is_anchor_or_remat) ++out.win_anchor_or_remat;
        return true;
    };

    // Helper: compile DAG candidate via integrated `dag_scheduler v2` (anchor + Stage 2.6 + <= 4-clone remat)
    auto try_commit_dag = [&](const std::vector<DagNode>& cand_dag, const std::string& tag,
                              bool allow_archive_near = true) -> bool {
        auto pr = prune_and_dedup_dag(p, cand_dag);
        if (pr.empty()) return false;
        pr = fast_algebraic_dag_polish(p, pr);
        const int dag_ops = static_cast<int>(pr.size() - p.starting_values.size());
        const int cur_best = static_cast<int>(P_best.size());
        if (dag_ops >= cur_best) {
            const int near_slack = (tag == "cluster_fan2" || tag == "hub_inject" ||
                                    tag == "core_1exit" || tag == "bal_r2r2") ? 1 : 2;
            const int min_new = (tag == "core_1exit" || tag == "bal_r2r2") ? 3 : 4;
            if (!allow_archive_near || opts.export_basins_path.empty() || dag_ops > cur_best + near_slack) {
                return false;
            }
            // Fast diversity pre-check: require >= min_new distinct non-start values vs P_best before scheduling!
            int new_non_start = 0;
            for (size_t u = p.starting_values.size(); u < pr.size(); ++u) {
                if (!best_non_start_set.count(pr[u].val)) {
                    if (++new_non_start >= min_new) break;
                }
            }
            if (new_non_start < min_new) return false;
        }
        const int remat_lim = std::max(0, std::min(4, cur_best - dag_ops - 1));
        const int n_trials = (dag_ops < cur_best) ? 64 : 16;
        std::vector<i64> anchors = extract_chronological_anchor_values(p, P_work);
        auto sr = schedule_dag_v2(p, pr, rng.next(), true, false, remat_lim, anchors, n_trials);
        if (!sr.valid) return false;
        bool rescued = sr.used_anchor || (sr.remat_clones > 0);
        return try_commit_prog(sr.program, tag, rescued, sr.peak_live);
    };

    // Pre-pass: fast SSA CSE + DCE + algebraic polish + dag_scheduler v2
    {
        auto p0 = post_cse_dce_program(p, P_best);
        try_commit_prog(p0, "leaf_r3", false);
        auto d0 = lift_program_to_dag(p, P_best);
        if (!d0.empty()) {
            auto dp = fast_algebraic_dag_polish(p, d0);
            const int dag_ops = static_cast<int>(dp.size() - p.starting_values.size());
            if (dag_ops < static_cast<int>(P_best.size())) {
                try_commit_dag(dp, "leaf_r3", false);
            }
        }
    }

    int max_t_bits = 0;
    i64 max_target = 1;
    for (i64 t : p.targets) {
        max_t_bits = std::max(max_t_bits, bitlen64(t));
        max_target = std::max(max_target, t);
    }
    if (opts.skip_tiny && static_cast<int>(P_best.size()) <= 10) {
        out.program = P_best;
        out.new_len = static_cast<int>(P_best.size());
        out.peak_ram_mb = get_process_peak_ram_mb();
        return out;
    }

    Engine1Context e1;
    Engine2Context e2;

    auto refresh_state = [&](std::vector<DagNode>& D_cur, DagInfo& info,
                             DagPressureProfile& press) -> bool {
        D_cur = lift_program_to_dag(p, P_work);
        if (D_cur.empty()) return false;
        info = analyze_dag(p, D_cur);
        std::vector<i64> anchors = extract_chronological_anchor_values(p, P_work);
        auto sr = schedule_dag_v2(p, D_cur, rng.next(), true, false, 0, anchors, 32);
        if (sr.valid) {
            if (sr.program.size() < P_best.size()) {
                try_commit_prog(sr.program, "leaf_r3", sr.used_anchor || sr.remat_clones > 0, sr.peak_live);
            }
            press = compute_dag_pressure_profile(p, D_cur, sr.topo_order);
        } else {
            press = DagPressureProfile{};
        }
        return true;
    };

    auto build_p_base_for_kept = [&](const std::vector<DagNode>& d_base,
                                     const std::vector<i64>& kept_targets,
                                     std::vector<Instr>& p_base_out) -> bool {
        p_base_out.clear();
        if (kept_targets.empty()) return true;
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
        std::vector<Instr> sliced = backward_slice_program_for_targets(p, P_work, kept_targets);
        bool ok_a = verify_program_exact(p_sub, sliced);
        std::vector<i64> anchors = extract_chronological_anchor_values(p_sub, sliced);
        auto sr = schedule_dag_v2(p_sub, d_base, rng.next(), false, true, 0, anchors, 32);
        bool ok_b = sr.valid && verify_program_exact(p_sub, sr.program);
        if (ok_a && ok_b) {
            p_base_out = (score_p_base(sr.program) < score_p_base(sliced)) ? std::move(sr.program) : std::move(sliced);
            return true;
        }
        if (ok_b) { p_base_out = std::move(sr.program); return true; }
        if (ok_a) { p_base_out = std::move(sliced); return true; }
        return false;
    };

    // Helper: Internal 1-Exit Shared-Core Cone MITM (`core_1exit`) + Balanced (2+2) 5-Op (`bal_r2r2`)
    // Reuses ONE shared V_all R_1/R_2/E1_R3 table (earliest-step collision preference) per pass!
    auto run_core_1exit_and_bal_r2r2_pass = [&](std::chrono::steady_clock::time_point pass_dl,
                                                std::vector<Instr>& neutral_kick_out) -> bool {
        neutral_kick_out.clear();
        if (!opts.enable_engine1 || (!opts.enable_core_1exit && !opts.enable_bal_r2r2)) return false;

        bool any_strict_win = false;
        int best_neutral_ndiff = -1;
        int best_neutral_pk = INF_INT;
        int best_neutral_atR = INF_INT;

        for (int pass_rep = 0; pass_rep < 3; ++pass_rep) {
            if (std::chrono::steady_clock::now() >= pass_dl) break;
            std::vector<DagNode> D_cur;
            DagInfo info;
            DagPressureProfile press;
            if (!refresh_state(D_cur, info, press) || info.targets.empty()) break;
            last_core_work_hash = cur_work_hash;

            const int N = info.N;
            const int n_sv = info.n_sv;

            // 1. Enumerate all strictly internal 1-exit shared_core cones (dom_gain >= 4)
            std::vector<PostDomCone> cones;
            int max_cone_dom = 0;
            bool has_cone_dom_ge5 = false;
            if (opts.enable_core_1exit) {
                for (int u = n_sv; u < N; ++u) {
                    if (info.node_to_target[u] >= 0) continue;     // strictly internal (non-target!)
                    if (info.node_aff_count[u] < 2) continue;      // shared_core (reach >= 2!)
                    PostDomCone cone = compute_post_dom_cone(D_cur, info, u);
                    if (cone.dom_gain < 4) continue;
                    max_cone_dom = std::max(max_cone_dom, cone.dom_gain);
                    if (cone.dom_gain >= 5) has_cone_dom_ge5 = true;
                    cones.push_back(std::move(cone));
                }
                // Prioritize largest dom_gain and smallest bit-length u!
                std::sort(cones.begin(), cones.end(), [](const PostDomCone& a, const PostDomCone& b) {
                    if (a.dom_gain != b.dom_gain) return a.dom_gain > b.dom_gain;
                    if (a.u_bitlen != b.u_bitlen) return a.u_bitlen < b.u_bitlen;
                    if (a.deps != b.deps) return a.deps > b.deps;
                    return a.u < b.u;
                });
            }

            // 2. Enumerate leaf targets with excl >= 5 for Balanced (2+2) R_2_probe op R_2
            struct LeafBalTarget {
                int tk = -1;
                int tnode = -1;
                i64 T = 0;
                int excl = 0;
                NodeBitset384 forb;
                std::unordered_set<i64> safe_vals;
            };
            std::vector<LeafBalTarget> bal_leaves;
            if (opts.enable_bal_r2r2) {
                for (size_t k = 0; k < info.targets.size(); ++k) {
                    if (info.excl_cost[k] < 5 || info.tnode[k] < n_sv) continue;
                    LeafBalTarget lb;
                    lb.tk = static_cast<int>(k);
                    lb.tnode = info.tnode[k];
                    lb.T = info.targets[k];
                    lb.excl = info.excl_cost[k];
                    lb.safe_vals.reserve(static_cast<size_t>(N) * 2 + 16);
                    for (int w = 0; w < N; ++w) {
                        bool is_excl = (w >= n_sv && info.node_aff_count[w] == 1 &&
                                        info.mask_has_target(w, static_cast<int>(k)));
                        if (is_excl) lb.forb.set(w);
                        else lb.safe_vals.insert(static_cast<i64>(D_cur[w].val));
                    }
                    bal_leaves.push_back(std::move(lb));
                }
                std::sort(bal_leaves.begin(), bal_leaves.end(),
                          [](const LeafBalTarget& a, const LeafBalTarget& b) {
                              if (a.excl != b.excl) return a.excl > b.excl;
                              return a.T < b.T;
                          });
            }

            if (cones.empty() && bal_leaves.empty()) break;

            // 3. Build ONE shared Engine-1 table on V_all with earliest-step collision preference!
            const size_t core_r2_cap = std::min<size_t>(ws.plan.eff_r2_cap, 12000000ULL);
            size_t core_e1_r3_cap = 0;
            if (opts.enable_core_1exit && max_cone_dom >= 5 && ws.plan.eff_r3_cap > 0) {
                const size_t max_r3_ram = (ws.plan.table_budget_bytes / 2ULL) / 13ULL;
                const size_t want_r3 = (opts.time_per_puzzle >= 14.0) ? 8000000ULL : 6000000ULL;
                core_e1_r3_cap = std::min<size_t>(
                    ws.plan.eff_r3_cap,
                    std::min<size_t>(want_r3, std::max<size_t>(4096ULL, max_r3_ram)));
            }
            build_engine1_tables(p, D_cur, &press, max_target, core_r2_cap,
                                 core_e1_r3_cap, num_threads, ws, e1, true);
            out.max_e1_r3_entries = std::max(out.max_e1_r3_entries, ws.r4_size);

            // Extract compact deduplicated R_2_probe slice (<= 16,384 entries)
            std::vector<uint32_t> r2_probe_idx;
            if (opts.enable_bal_r2r2 && ws.table_size > 0 && (has_cone_dom_ge5 || !bal_leaves.empty())) {
                r2_probe_idx = extract_r2_probe_slice(ws, e1, max_target, 16384ULL);
            }

            // 4. Parallel probe across ALL internal cones + ALL bal_r2r2 leaf targets!
            const size_t NC = cones.size();
            const size_t NL = bal_leaves.size();
            std::vector<std::vector<CoreRankedCand>> cone_cands(NC);
            std::vector<std::vector<CoreRankedCand>> leaf_cands(NL);

            auto probe_dl = std::min(pass_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(1600));
            const int T_probe = std::max(1, std::min(num_threads, SharedGbWorkspace::MAX_THREADS));
            const int64_t total_jobs = static_cast<int64_t>(NC + NL);

#ifdef _OPENMP
#pragma omp parallel for num_threads(T_probe) schedule(dynamic, 1)
#endif
            for (int64_t ji = 0; ji < total_jobs; ++ji) {
                if (std::chrono::steady_clock::now() >= probe_dl) continue;
                size_t u_ji = static_cast<size_t>(ji);
                if (u_ji < NC) {
                    probe_core_1exit_single_cone(p, D_cur, cones[u_ji], press, ws, e1,
                                                 r2_probe_idx, opts.enable_bal_r2r2,
                                                 probe_dl, cone_cands[u_ji]);
                } else {
                    size_t li = u_ji - NC;
                    const auto& lb = bal_leaves[li];
                    int anchor_st = (press.valid && lb.tnode < static_cast<int>(press.pos_of.size()))
                                        ? press.pos_of[lb.tnode]
                                        : -1;
                    int leaf_bud = std::min(5, lb.excl);
                    probe_bal_r2r2_against_r2(lb.T, p.value_limit, ws, e1, r2_probe_idx,
                                              &lb.forb, lb.safe_vals, press, n_sv, anchor_st,
                                              leaf_bud, probe_dl, leaf_cands[li]);
                }
            }

            // 5. Targeted Collision-Free Mini-R_2 Fallback for up to top-4 largest cones (dom_gain >= 5)
            //    that got zero cycle-free strict hits from the shared table!
            int mini_done = 0;
            for (size_t ci = 0; ci < NC && mini_done < 4; ++ci) {
                if (std::chrono::steady_clock::now() >= pass_dl) break;
                if (cones[ci].dom_gain < 5) continue;
                bool has_strict = false;
                for (const auto& cc : cone_cands[ci]) {
                    if (cc.cost < cones[ci].dom_gain) { has_strict = true; break; }
                }
                if (has_strict) continue;
                auto mdl = std::min(pass_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(10));
                run_cone_mini_r2_fallback(p, D_cur, cones[ci], press, e1, mdl, cone_cands[ci]);
                ++mini_done;
            }

            // Release E1_R3 buffer immediately under --no-r4 so peak RAM stays well under 1 GB!
            if (!opts.enable_r4 && ws.r4_vals.capacity() > 0) {
                ws.r4_vals.clear(); ws.r4_vals.shrink_to_fit();
                ws.r4_r3idx.clear(); ws.r4_r3idx.shrink_to_fit();
                ws.r4_opv.clear(); ws.r4_opv.shrink_to_fit();
                ws.r4_size = 0;
            }

            // 6. Register-Aware Top-K (K=4) Compilation for Internal Cones!
            auto cand_cmp = [](const CoreRankedCand& a, const CoreRankedCand& b) {
                if (a.cost != b.cost) return a.cost < b.cost;
                if (a.dead_before_peak_pulls != b.dead_before_peak_pulls) {
                    return a.dead_before_peak_pulls < b.dead_before_peak_pulls;
                }
                if (a.max_span_ext != b.max_span_ext) return a.max_span_ext < b.max_span_ext;
                return a.bp_score < b.bp_score;
            };

            bool rep_won = false;
            std::vector<i64> work_anchors = extract_chronological_anchor_values(p, P_work);
            int neutral_compiled_cnt = 0;

            for (size_t ci = 0; ci < NC && !rep_won; ++ci) {
                if (std::chrono::steady_clock::now() >= pass_dl) break;
                auto& cvec = cone_cands[ci];
                if (cvec.empty()) continue;
                std::sort(cvec.begin(), cvec.end(), cand_cmp);

                // Select up to Top-K=4 distinct ranked candidates (+ 1 neutral diverse candidate if needed)
                std::vector<size_t> try_idxs;
                for (size_t i = 0; i < cvec.size() && try_idxs.size() < 4; ++i) try_idxs.push_back(i);
                bool has_neutral_in_top4 = false;
                for (size_t idx : try_idxs) if (cvec[idx].cost == cones[ci].dom_gain) has_neutral_in_top4 = true;
                if (!has_neutral_in_top4) {
                    for (size_t i = 4; i < cvec.size(); ++i) {
                        if (cvec[i].cost == cones[ci].dom_gain) { try_idxs.push_back(i); break; }
                    }
                }

                for (size_t idx : try_idxs) {
                    if (std::chrono::steady_clock::now() >= pass_dl) break;
                    const auto& cand = cvec[idx];
                    auto pr = splice_single_dom_collapse(p, D_cur, cones[ci], cand.steps);
                    if (pr.empty()) continue;
                    pr = fast_algebraic_dag_polish(p, pr);
                    const int dag_ops = static_cast<int>(pr.size() - static_cast<size_t>(n_sv));
                    const int cur_best = static_cast<int>(P_best.size());
                    const std::string tag = cand.from_bal_r2r2 ? "bal_r2r2" : "core_1exit";

                    if (dag_ops < cur_best) {
                        const int remat_lim = std::max(0, std::min(6, cur_best - dag_ops));
                        auto sr = schedule_dag_v2(p, pr, rng.next(), true, false, remat_lim, work_anchors, 64);
                        if (!sr.valid) continue;
                        bool rescued = sr.used_anchor || (sr.remat_clones > 0);
                        if (try_commit_prog(sr.program, tag, rescued, sr.peak_live)) {
                            any_strict_win = true;
                            rep_won = true;
                            break;
                        }
                        // Also capture delta == 0 neutral core-cone swap on remat-heavy puzzles (where dag_ops < cur_best)!
                        if (static_cast<int>(sr.program.size()) == cur_best && verify_program_exact(p, sr.program)) {
                            int ndiff_best = 0;
                            for (size_t u = static_cast<size_t>(n_sv); u < pr.size(); ++u) {
                                if (!best_non_start_set.count(pr[u].val)) ++ndiff_best;
                            }
                            if (ndiff_best >= 3) {
                                int pk_c = 48, atR_c = 0;
                                compute_prog_pressure(p, sr.program, pk_c, atR_c);
                                u64 chash = hash_prog_vals(sr.program);
                                if (!visited_work_hashes.count(chash)) {
                                    if (ndiff_best > best_neutral_ndiff ||
                                        (ndiff_best == best_neutral_ndiff &&
                                         (pk_c < best_neutral_pk ||
                                          (pk_c == best_neutral_pk && atR_c < best_neutral_atR)))) {
                                        best_neutral_ndiff = ndiff_best;
                                        best_neutral_pk = pk_c;
                                        best_neutral_atR = atR_c;
                                        neutral_kick_out = sr.program;
                                    }
                                }
                            }
                        }
                    } else if (dag_ops <= cur_best + 1 && neutral_compiled_cnt < 18) {
                        // Neutral (delta == 0) or +1 low-pressure core-cone swap!
                        int ndiff_best = 0;
                        for (size_t u = static_cast<size_t>(n_sv); u < pr.size(); ++u) {
                            if (!best_non_start_set.count(pr[u].val)) ++ndiff_best;
                        }
                        if (ndiff_best < 3) continue;
                        ++neutral_compiled_cnt;
                        auto sr = schedule_dag_v2(p, pr, rng.next(), true, false, 0, work_anchors, 24);
                        if (!sr.valid || !verify_program_exact(p, sr.program)) continue;
                        std::vector<Instr> pol = post_cse_dce_program(p, sr.program);
                        const std::vector<Instr>& comp =
                            (pol.size() < sr.program.size() && verify_program_exact(p, pol)) ? pol : sr.program;
                        const int comp_len = static_cast<int>(comp.size());
                        if (comp_len < cur_best) {
                            bool rescued = sr.used_anchor || (sr.remat_clones > 0);
                            if (try_commit_prog(comp, tag, rescued, sr.peak_live)) {
                                any_strict_win = true;
                                rep_won = true;
                                break;
                            }
                        } else {
                            int pk_c = 48, atR_c = 0;
                            compute_prog_pressure(p, comp, pk_c, atR_c);
                            const bool lower_press =
                                (pk_c < best_peak_live) ||
                                (pk_c == best_peak_live && atR_c < best_steps_at_R);
                            if (comp_len == cur_best || (comp_len == cur_best + 1 && lower_press)) {
                                if (!opts.export_basins_path.empty()) {
                                    archive.submit_program(p, comp, tag, cur_best, pk_c, atR_c);
                                }
                                if (comp_len == cur_best) {
                                    u64 chash = hash_prog_vals(comp);
                                    if (!visited_work_hashes.count(chash)) {
                                        if (ndiff_best > best_neutral_ndiff ||
                                            (ndiff_best == best_neutral_ndiff &&
                                             (pk_c < best_neutral_pk ||
                                              (pk_c == best_neutral_pk && atR_c < best_neutral_atR)))) {
                                            best_neutral_ndiff = ndiff_best;
                                            best_neutral_pk = pk_c;
                                            best_neutral_atR = atR_c;
                                            neutral_kick_out = comp;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 7. Compile Top-K=4 Balanced (2+2) R_2 op R_2 Leaf Candidates!
            for (size_t li = 0; li < NL && !rep_won; ++li) {
                if (std::chrono::steady_clock::now() >= pass_dl) break;
                auto& lvec = leaf_cands[li];
                if (lvec.empty()) continue;
                std::sort(lvec.begin(), lvec.end(), cand_cmp);
                const auto& lb = bal_leaves[li];

                std::vector<DagNode> d_sub;
                std::vector<i64> m_sub, k_sub;
                drop_nodes_and_prune(D_cur, info, {lb.tnode}, d_sub, m_sub, k_sub);
                if (m_sub.size() != 1 || m_sub[0] != lb.T) continue;

                const size_t try_n = std::min<size_t>(lvec.size(), 4ULL);
                for (size_t idx = 0; idx < try_n; ++idx) {
                    if (std::chrono::steady_clock::now() >= pass_dl) break;
                    std::vector<DagNode> d_try = d_sub;
                    if (!append_chain_to_dag(p, d_try, lvec[idx].steps)) continue;
                    auto pr = prune_and_dedup_dag(p, d_try);
                    if (pr.empty()) continue;
                    pr = fast_algebraic_dag_polish(p, pr);
                    const int dag_ops = static_cast<int>(pr.size() - static_cast<size_t>(n_sv));
                    const int cur_best = static_cast<int>(P_best.size());

                    if (dag_ops < cur_best) {
                        const int remat_lim = std::max(0, std::min(4, cur_best - dag_ops - 1));
                        auto sr = schedule_dag_v2(p, pr, rng.next(), true, false, remat_lim, work_anchors, 64);
                        if (!sr.valid) continue;
                        bool rescued = sr.used_anchor || (sr.remat_clones > 0);
                        if (try_commit_prog(sr.program, "bal_r2r2", rescued, sr.peak_live)) {
                            any_strict_win = true;
                            rep_won = true;
                            break;
                        }
                    } else if (dag_ops == cur_best && !opts.export_basins_path.empty() && neutral_compiled_cnt < 24) {
                        int ndiff_best = 0;
                        for (size_t u = static_cast<size_t>(n_sv); u < pr.size(); ++u) {
                            if (!best_non_start_set.count(pr[u].val)) ++ndiff_best;
                        }
                        if (ndiff_best < 3) continue;
                        ++neutral_compiled_cnt;
                        auto sr = schedule_dag_v2(p, pr, rng.next(), true, false, 0, work_anchors, 20);
                        if (!sr.valid || !verify_program_exact(p, sr.program)) continue;
                        int pk_c = 48, atR_c = 0;
                        compute_prog_pressure(p, sr.program, pk_c, atR_c);
                        if (static_cast<int>(sr.program.size()) == cur_best) {
                            archive.submit_program(p, sr.program, "bal_r2r2", cur_best, pk_c, atR_c);
                        }
                    }
                }
            }

            if (!rep_won) break;
        }
        return any_strict_win;
    };

    // Helper: Joint `fan=2` & `fan=3-4` Cluster Ruin (Step 2A) + Hub Injection (Step 2B)
    auto run_fan234_cluster_pass = [&](int max_clusters, bool jitter,
                                       std::chrono::steady_clock::time_point pass_deadline) -> bool {
        if (!opts.enable_cluster_ruin) return false;
        bool any_improved = false;
        std::unordered_set<u64> tried_masks;

        for (int c_iter = 0; c_iter < max_clusters; ++c_iter) {
            if (std::chrono::steady_clock::now() >= pass_deadline) break;
            std::vector<DagNode> D_cur;
            DagInfo info;
            DagPressureProfile press;
            if (!refresh_state(D_cur, info, press)) break;

            auto clusters = enumerate_fan234_clusters(info, rng, jitter);
            int pick_idx = -1;
            for (size_t ci = 0; ci < clusters.size(); ++ci) {
                if (!tried_masks.count(clusters[ci].mask)) {
                    pick_idx = static_cast<int>(ci);
                    break;
                }
            }
            if (pick_idx < 0) break;

            const FanCluster fc = clusters[static_cast<size_t>(pick_idx)];
            tried_masks.insert(fc.mask);

            std::vector<int> drop_seeds;
            for (int tk : fc.target_indices) {
                if (info.tnode[tk] >= info.n_sv) drop_seeds.push_back(info.tnode[tk]);
            }
            if (drop_seeds.empty()) continue;

            std::vector<DagNode> d_base;
            std::vector<i64> missing, kept;
            drop_nodes_and_prune(D_cur, info, drop_seeds, d_base, missing, kept);
            if (missing.size() < 2) continue;

            const int removed_ops = static_cast<int>(D_cur.size() - d_base.size());
            if (removed_ops < 4) continue;
            const int max_new_ops = removed_ops - 1;  // Strictly shorter than D_cur!

            // Build compact fast R1/R2 lookup over d_base (< 5 ms)
            CompactClusterR2 cr2;
            cr2.build(d_base, p.value_limit, 100000);

            // Estimate individual repair costs to rank hardest-first
            const size_t K = missing.size();
            std::vector<int> indiv_cost(K, INF_INT);
            for (size_t i = 0; i < K; ++i) {
                std::vector<RepairStep> st;
                int c = cr2.lookup_steps(missing[i], st);
                indiv_cost[i] = (c < INF_INT) ? c : bitlen64(missing[i]);
            }

            // -------- Step 2A: Joint Cluster Freeze/Rebuild (3 Orderings + Immediate Intermediates!) --------
            std::vector<std::vector<size_t>> orderings;
            {
                std::vector<size_t> o_asc(K), o_desc(K), o_hard(K);
                std::iota(o_asc.begin(), o_asc.end(), 0);
                std::sort(o_asc.begin(), o_asc.end(), [&](size_t a, size_t b) { return missing[a] < missing[b]; });
                o_desc = o_asc;
                std::reverse(o_desc.begin(), o_desc.end());
                std::iota(o_hard.begin(), o_hard.end(), 0);
                std::sort(o_hard.begin(), o_hard.end(), [&](size_t a, size_t b) {
                    if (indiv_cost[a] != indiv_cost[b]) return indiv_cost[a] > indiv_cost[b];
                    return missing[a] > missing[b];
                });
                orderings.push_back(o_asc);
                if (o_desc != o_asc) orderings.push_back(o_desc);
                if (o_hard != o_asc && o_hard != o_desc) orderings.push_back(o_hard);
            }

            bool cluster_won = false;
            const int allow_slack = (!opts.export_basins_path.empty()) ? 2 : 0;
            const bool boost_beam = (!opts.enable_r4 || opts.time_per_puzzle >= 14.0) && (c_iter < 8);
            const int cl_beam_ms = boost_beam ? 75 : 35;
            const int cl_beam_w = boost_beam
                                      ? ((opts.beam_w >= 400) ? 420 : opts.beam_w)
                                      : std::min(opts.beam_w, 280);

            // Map missing targets to their original exclusive cost in D_cur (for +1 slack exploration)
            std::unordered_map<i64, int> orig_excl_map;
            for (size_t k = 0; k < info.targets.size(); ++k) orig_excl_map[info.targets[k]] = info.excl_cost[k];

            for (const auto& ord : orderings) {
                if (std::chrono::steady_clock::now() >= pass_deadline) break;
                i64 T0 = missing[ord[0]];
                std::vector<i64> peer_targets;
                peer_targets.reserve(K - 1);
                for (size_t pos = 1; pos < K; ++pos) peer_targets.push_back(missing[ord[pos]]);

                // Upgrade 3B: Collect diverse candidate chains for T_0 (cr2 + 2 diverse fast-beam runs
                // with +1 slack exploration when cluster_excl_ops >= 10), score by
                // (chain_len, sum_min_bit_gap_to_remaining_targets), and expand top K <= 3!
                std::vector<std::vector<RepairStep>> raw_t0_alts;
                auto add_t0_cand = [&](std::vector<RepairStep>&& ch) {
                    std::vector<i64> sig;
                    sig.reserve(ch.size());
                    for (const auto& st : ch) sig.push_back(st.val);
                    std::sort(sig.begin(), sig.end());
                    for (const auto& ex : raw_t0_alts) {
                        if (ex.size() != ch.size()) continue;
                        std::vector<i64> esig;
                        esig.reserve(ex.size());
                        for (const auto& st : ex) esig.push_back(st.val);
                        std::sort(esig.begin(), esig.end());
                        if (esig == sig) return;
                    }
                    raw_t0_alts.push_back(std::move(ch));
                };

                {
                    std::vector<RepairStep> r2st;
                    int r2c = cr2.lookup_steps(T0, r2st);
                    if (r2c <= max_new_ops + allow_slack) add_t0_cand(std::move(r2st));
                }
                if (opts.enable_beam) {
                    int orig_ex0 = orig_excl_map.count(T0) ? orig_excl_map[T0] : (removed_ops / static_cast<int>(K));
                    int b0 = std::min(max_new_ops + allow_slack, 10);
                    auto dl0 = std::min(pass_deadline,
                                        std::chrono::steady_clock::now() + std::chrono::milliseconds(boost_beam ? 65 : 40));
                    std::vector<std::vector<RepairStep>> balts1;
                    fast_beam_repair_target_multi(p, d_base, T0, b0, cl_beam_w, 4, dl0, balts1,
                                                  5.4, 0ULL, &peer_targets);
                    for (auto& bc : balts1) add_t0_cand(std::move(bc));

                    // Second diverse beam pass (distinct slope + seed + peer bonus + optional +1 slack op!)
                    if (std::chrono::steady_clock::now() < pass_deadline &&
                        (raw_t0_alts.size() < 3 || fc.cluster_excl_ops >= 10)) {
                        int b0_slack = b0;
                        if (fc.cluster_excl_ops >= 10) {
                            int min_found = raw_t0_alts.empty() ? orig_ex0
                                                                : static_cast<int>(raw_t0_alts[0].size());
                            b0_slack = std::min(max_new_ops + allow_slack,
                                                std::min(11, std::max(orig_ex0, min_found) + 1));
                        }
                        auto dl0b = std::min(pass_deadline,
                                             std::chrono::steady_clock::now() + std::chrono::milliseconds(boost_beam ? 55 : 30));
                        std::vector<std::vector<RepairStep>> balts2;
                        fast_beam_repair_target_multi(p, d_base, T0, b0_slack, cl_beam_w, 4, dl0b, balts2,
                                                      4.2, rng.next(), &peer_targets);
                        for (auto& bc : balts2) add_t0_cand(std::move(bc));
                    }
                }

                // Rank T_0 chains by (chain_len, sum_min_bit_gap_to_remaining_targets) and keep top K <= 3
                struct ScoredT0 {
                    size_t idx;
                    int len;
                    int gap_sum;
                };
                std::vector<ScoredT0> scored_t0;
                scored_t0.reserve(raw_t0_alts.size());
                for (size_t ci = 0; ci < raw_t0_alts.size(); ++ci) {
                    const auto& ch = raw_t0_alts[ci];
                    int gsum = 0;
                    for (i64 pt : peer_targets) {
                        int mg = min_bit_gap_hub(pt, T0);
                        for (const auto& st : ch) mg = std::min(mg, min_bit_gap_hub(pt, st.val));
                        gsum += mg;
                    }
                    scored_t0.push_back(ScoredT0{ci, static_cast<int>(ch.size()), gsum});
                }
                std::sort(scored_t0.begin(), scored_t0.end(), [](const ScoredT0& a, const ScoredT0& b) {
                    if (a.len != b.len) return a.len < b.len;
                    if (a.gap_sum != b.gap_sum) return a.gap_sum < b.gap_sum;
                    return a.idx < b.idx;
                });

                std::vector<std::vector<RepairStep>> t0_alts;
                if (!scored_t0.empty()) {
                    t0_alts.push_back(raw_t0_alts[scored_t0[0].idx]);
                    std::unordered_set<size_t> picked_idx = {scored_t0[0].idx};
                    const int min_t0_len = scored_t0[0].len;
                    // If cluster_excl_ops >= 10, reserve a slot for the best stepping-stone chain within +1 slack!
                    if (fc.cluster_excl_ops >= 10 && scored_t0.size() > 1) {
                        size_t best_ss = scored_t0[0].idx;
                        int best_ss_gap = scored_t0[0].gap_sum;
                        for (const auto& sc : scored_t0) {
                            if (picked_idx.count(sc.idx)) continue;
                            if (sc.len <= min_t0_len + 1 && sc.gap_sum < best_ss_gap) {
                                best_ss_gap = sc.gap_sum;
                                best_ss = sc.idx;
                            }
                        }
                        if (!picked_idx.count(best_ss)) {
                            picked_idx.insert(best_ss);
                            t0_alts.push_back(raw_t0_alts[best_ss]);
                        }
                    }
                    for (const auto& sc : scored_t0) {
                        if (t0_alts.size() >= 3) break;
                        if (picked_idx.insert(sc.idx).second) t0_alts.push_back(raw_t0_alts[sc.idx]);
                    }
                }

                for (const auto& first_chain : t0_alts) {
                    if (std::chrono::steady_clock::now() >= pass_deadline) break;
                    std::vector<DagNode> d_cand = d_base;
                    std::unordered_set<i64> cur_vals = cr2.base_set;
                    if (!append_chain_to_dag(p, d_cand, first_chain)) continue;
                    for (size_t k = d_base.size(); k < d_cand.size(); ++k) cur_vals.insert(static_cast<i64>(d_cand[k].val));

                    int used_new = static_cast<int>(d_cand.size() - d_base.size());
                    bool ok_all = (used_new <= max_new_ops + allow_slack);
                    bool used_bridge = false;

                    for (size_t pos = 1; pos < K && ok_all; ++pos) {
                        i64 Ti = missing[ord[pos]];
                        if (cur_vals.count(Ti)) continue;
                        int rem_bud = (max_new_ops + allow_slack) - used_new;
                        if (rem_bud <= 0) { ok_all = false; break; }

                        std::vector<RepairStep> best_st;
                        int best_c = rem_bud + 1;
                        bool ti_from_bridge = false;

                        // Check 1-op direct link against ALL newly added intermediates + targets in d_cand!
                        for (size_t u = d_base.size(); u < d_cand.size() && best_c > 1; ++u) {
                            i64 x = static_cast<i64>(d_cand[u].val);
                            if (Ti > x && cur_vals.count(Ti - x)) {
                                best_c = 1; best_st = {RepairStep{Ti, x, Ti - x, OP_ADD}}; break;
                            }
                            if (x > Ti && cur_vals.count(x - Ti)) {
                                best_c = 1; best_st = {RepairStep{Ti, x, x - Ti, OP_SUB}}; break;
                            }
                            if (static_cast<i128>(Ti) + x <= p.value_limit && cur_vals.count(Ti + x)) {
                                best_c = 1; best_st = {RepairStep{Ti, Ti + x, x, OP_SUB}}; break;
                            }
                            if (x > 1 && (Ti % x) == 0 && cur_vals.count(Ti / x)) {
                                best_c = 1; best_st = {RepairStep{Ti, x, Ti / x, OP_MUL}}; break;
                            }
                            if (x > 1 && static_cast<i128>(Ti) * x <= p.value_limit && cur_vals.count(Ti * x)) {
                                best_c = 1; best_st = {RepairStep{Ti, Ti * x, x, OP_DIV}}; break;
                            }
                        }

                        // Upgrade 3A: Incremental 2-Op New-Node Bridge anchored on N_new!
                        if (best_c > 2 && rem_bud >= 2) {
                            std::vector<RepairStep> b2st;
                            int c2 = probe_2op_new_node_bridge(d_cand, d_base.size(), cur_vals, cr2,
                                                               Ti, p.value_limit, b2st);
                            if (c2 < best_c) {
                                best_c = c2;
                                best_st = std::move(b2st);
                                ti_from_bridge = true;
                            }
                        }

                        // Check compact R2 lookup from d_base
                        if (best_c > 2) {
                            std::vector<RepairStep> r2st, cln;
                            if (cr2.lookup_steps(Ti, r2st) < best_c) {
                                int c = finalize_and_verify_chain(cur_vals, Ti, p.value_limit, r2st, cln);
                                if (c < best_c) { best_c = c; best_st = std::move(cln); ti_from_bridge = false; }
                            }
                        }

                        // Upgrade 3C: Adaptive cluster beam on enriched d_cand (75ms/w=420 when boosted!)
                        if (opts.enable_beam && best_c > 1) {
                            int b_bud = std::min(rem_bud, best_c - 1);
                            if (b_bud >= 1) {
                                auto dli = std::min(pass_deadline,
                                                    std::chrono::steady_clock::now() + std::chrono::milliseconds(cl_beam_ms));
                                std::vector<RepairStep> bsteps;
                                if (fast_beam_repair_target(p, d_cand, Ti, b_bud, cl_beam_w, dli, bsteps)) {
                                    if (static_cast<int>(bsteps.size()) < best_c) {
                                        best_c = static_cast<int>(bsteps.size());
                                        best_st = std::move(bsteps);
                                        ti_from_bridge = false;
                                    }
                                }
                            }
                        }

                        if (best_c > rem_bud) { ok_all = false; break; }
                        if (ti_from_bridge) used_bridge = true;
                        size_t prev_sz = d_cand.size();
                        if (!append_chain_to_dag(p, d_cand, best_st)) { ok_all = false; break; }
                        for (size_t k = prev_sz; k < d_cand.size(); ++k) cur_vals.insert(static_cast<i64>(d_cand[k].val));
                        used_new += static_cast<int>(d_cand.size() - prev_sz);
                    }

                    if (ok_all && try_commit_dag(d_cand, "cluster_fan2", true)) {
                        if (used_bridge) ++out.cluster_bridge_hits;
                        any_improved = true;
                        cluster_won = true;
                        break;
                    }
                }
                if (cluster_won) break;
            }
            if (cluster_won) continue;

            // -------- Step 2B: Supercharged Common-Quotient, Congruence & 2-Op Hub Injection --------
            if (std::chrono::steady_clock::now() >= pass_deadline) break;

            // 1. Collect candidate hubs h:
            //    (a) |T_i - T_j|, gcd(T_i, T_j), near-GCD, small stems T_i / q
            //    (b) Upgrade 4: Common-Quotient / Congruence hubs h = round(T_i / q) for q in {2..32} U V_base[2..4096]
            //        PLUS |T_i +- T_j| / d for d in {1,2,3,4,5,6,8,9,10,12,16} when exact or residual <= 64
            //    (c) Backward 1-step collisions across targets in C
            //    (d) Top R1 & R2 values reducing sum min_bit_gap across ALL targets in C!
            std::unordered_map<i64, int> hub_votes;
            hub_votes.reserve(2048);
            auto vote_hub = [&](i64 h, int w) {
                if (h < 2 || h > p.value_limit || cr2.base_set.count(h)) return;
                hub_votes[h] += w;
            };

            // (a) Pairwise differences, GCDs, near-GCDs, small stems + |T_i +- T_j| / d
            static constexpr i64 DIV_LIST[11] = {1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16};
            const i128 vl128 = static_cast<i128>(p.value_limit);
            for (size_t i = 0; i < K; ++i) {
                for (size_t j = i + 1; j < K; ++j) {
                    i64 a = missing[i], b = missing[j];
                    i64 diff = (a > b) ? (a - b) : (b - a);
                    if (diff >= 2) vote_hub(diff, 20);
                    i64 g = gcd_i64(a, b);
                    if (g >= 4) vote_hub(g, 25);
                    for (int s1 = -4; s1 <= 4; ++s1) {
                        for (int s2 = -4; s2 <= 4; ++s2) {
                            if (s1 == 0 && s2 == 0) continue;
                            if (a + s1 < 2 || b + s2 < 2) continue;
                            i64 ng = gcd_i64(a + s1, b + s2);
                            if (ng >= 16) vote_hub(ng, 15);
                        }
                    }
                    // |T_i +- T_j| / d for d in {1,2,3,4,5,6,8,9,10,12,16}
                    i128 combos[2] = {static_cast<i128>(diff), static_cast<i128>(a) + static_cast<i128>(b)};
                    for (i128 cval : combos) {
                        for (i64 d : DIV_LIST) {
                            if (cval < static_cast<i128>(d) * 2) continue;
                            i128 h0 = cval / d;
                            i128 rem0 = cval - h0 * d;
                            i128 h_c = (rem0 * 2 <= d) ? h0 : (h0 + 1);
                            i128 err = (rem0 * 2 <= d) ? rem0 : (d - rem0);
                            if (err > 64 || h_c < 4 || h_c > vl128) continue;
                            i64 hv = static_cast<i64>(h_c);
                            if (cr2.base_set.count(hv)) continue;
                            // Verify alignment against both targets a, b to prioritize true congruence hubs!
                            i64 qa = (a + hv / 2) / hv;
                            i64 qb = (b + hv / 2) / hv;
                            int w = (err == 0) ? 32 : 16;
                            if (qa >= 1 && qb >= 1) {
                                i128 da = static_cast<i128>(a) - static_cast<i128>(qa) * hv;
                                i128 db = static_cast<i128>(b) - static_cast<i128>(qb) * hv;
                                i128 ra = (da >= 0) ? da : -da;
                                i128 rb = (db >= 0) ? db : -db;
                                if (ra <= (1LL << 16) && rb <= (1LL << 16)) w += 45;
                                else if ((ra == 0 || (ra <= vl128 && cr2.base_set.count(static_cast<i64>(ra)))) &&
                                         (rb == 0 || (rb <= vl128 && cr2.base_set.count(static_cast<i64>(rb))))) {
                                    w += 55;
                                }
                            }
                            vote_hub(hv, w);
                        }
                    }
                }
                for (i64 q = 2; q <= 16; ++q) {
                    if (missing[i] >= 2 * q) {
                        i64 stem = missing[i] / q;
                        if (stem >= 4) vote_hub(stem, 4);
                        if ((missing[i] % q) != 0 && stem + 1 <= p.value_limit) vote_hub(stem + 1, 3);
                    }
                }
            }

            // (b) Upgrade 4: Common-Quotient / Congruence Hubs h = round(T_i / q)
            std::vector<i64> q_list;
            q_list.reserve(96);
            std::unordered_set<i64> q_seen;
            q_seen.reserve(192);
            for (i64 q = 2; q <= 32; ++q) {
                if (q_seen.insert(q).second) q_list.push_back(q);
            }
            for (const auto& dn : d_base) {
                i64 qv = static_cast<i64>(dn.val);
                if (qv >= 2 && qv <= 4096 && q_seen.insert(qv).second) q_list.push_back(qv);
            }
            for (size_t i = 0; i < K; ++i) {
                i64 Ti = missing[i];
                for (i64 q : q_list) {
                    if (Ti < q * 2) continue;
                    i64 h = (Ti + q / 2) / q;
                    if (h < 4 || h > p.value_limit || cr2.base_set.count(h)) continue;
                    i128 pi = static_cast<i128>(q) * h;
                    i128 ri128 = (static_cast<i128>(Ti) >= pi) ? (static_cast<i128>(Ti) - pi)
                                                               : (pi - static_cast<i128>(Ti));
                    bool ok_i = (ri128 <= (1LL << 16)) ||
                                (ri128 <= vl128 && (cr2.base_set.count(static_cast<i64>(ri128)) ||
                                                    cr2.r1_map.count(static_cast<i64>(ri128))));
                    if (!ok_i) continue;

                    for (size_t j = 0; j < K; ++j) {
                        if (j == i) continue;
                        i64 Tj = missing[j];
                        i64 qj = (Tj + h / 2) / h;
                        if (qj < 1) continue;
                        i128 pj = static_cast<i128>(qj) * h;
                        i128 rj128 = (static_cast<i128>(Tj) >= pj) ? (static_cast<i128>(Tj) - pj)
                                                                   : (pj - static_cast<i128>(Tj));
                        bool ok_j = (rj128 <= (1LL << 16)) ||
                                    (rj128 <= vl128 && (cr2.base_set.count(static_cast<i64>(rj128)) ||
                                                        cr2.r1_map.count(static_cast<i64>(rj128))));
                        if (!ok_j) continue;
                        int w = 55;
                        if (ri128 == 0) w += 25;
                        else if (ri128 <= vl128 && cr2.base_set.count(static_cast<i64>(ri128))) w += 20;
                        if (rj128 == 0) w += 25;
                        else if (rj128 <= vl128 && cr2.base_set.count(static_cast<i64>(rj128))) w += 20;
                        if (cr2.base_set.count(q)) w += 15;
                        if (cr2.base_set.count(qj)) w += 15;
                        vote_hub(h, w);
                    }
                }
            }

            // (c) Backward 1-step neighborhood collisions across missing[0..K-1]
            std::unordered_map<i64, uint8_t> bwd_mask;
            bwd_mask.reserve(2048);
            const size_t nv_bwd = std::min<size_t>(cr2.v_vals.size(), 48);
            for (size_t ti = 0; ti < K; ++ti) {
                i64 T = missing[ti];
                uint8_t bit = static_cast<uint8_t>(1U << ti);
                for (size_t vi = 0; vi < nv_bwd; ++vi) {
                    i64 v = cr2.v_vals[vi];
                    if (T > v) bwd_mask[T - v] |= bit;
                    if (static_cast<i128>(T) + v <= p.value_limit) bwd_mask[T + v] |= bit;
                    if (v > T) bwd_mask[v - T] |= bit;
                    if (v > 1 && (T % v) == 0) bwd_mask[T / v] |= bit;
                    if (v > 1 && static_cast<i128>(T) * v <= p.value_limit) bwd_mask[T * v] |= bit;
                }
            }
            for (const auto& [h, mk] : bwd_mask) {
                int pc = __builtin_popcount(mk);
                if (pc >= 2) vote_hub(h, pc * 40);
            }

            // (d) Score R1 and sampled R2 values by total min_bit_gap reduction across ALL targets in C!
            int base_gap_sum = 0;
            for (size_t ti = 0; ti < K; ++ti) {
                int mg = bitlen64(missing[ti]);
                for (i64 v : cr2.v_vals) mg = std::min(mg, min_bit_gap_hub(missing[ti], v));
                base_gap_sum += mg;
            }

            struct HubCand { i64 val; int score; int known_cost; };
            std::vector<HubCand> hcands;
            std::vector<HubCand> r2_hub_cands;
            hcands.reserve(96);
            r2_hub_cands.reserve(64);

            for (const auto& [h, v_w] : hub_votes) {
                int gap_sum = 0;
                for (size_t ti = 0; ti < K; ++ti) gap_sum += min_bit_gap_hub(missing[ti], h);
                std::vector<RepairStep> tmp;
                int kc = cr2.lookup_steps(h, tmp);
                int red = base_gap_sum - gap_sum;
                if (red > 0 || v_w >= 40) {
                    int sc = red * 16 + v_w - (kc < INF_INT ? kc * 12 : 30);
                    hcands.push_back(HubCand{h, sc, kc});
                    if (kc == 2) r2_hub_cands.push_back(HubCand{h, sc + 24, 2});
                }
            }

            // Also scan R1 and up to 8192 strided R2 entries for strong bit-gap reducers
            for (size_t i = 0; i < cr2.r1_vals.size(); ++i) {
                i64 h = cr2.r1_vals[i];
                int gap_sum = 0;
                for (size_t ti = 0; ti < K; ++ti) gap_sum += min_bit_gap_hub(missing[ti], h);
                int red = base_gap_sum - gap_sum;
                if (red >= 6) hcands.push_back(HubCand{h, red * 20 - 12, 1});
            }
            const size_t r2_scan = std::min<size_t>(cr2.r2_vals.size(), 8192);
            for (size_t k = 0; k < r2_scan; ++k) {
                size_t idx = (r2_scan == cr2.r2_vals.size()) ? k : ((k * cr2.r2_vals.size()) / r2_scan);
                i64 h = cr2.r2_vals[idx];
                int gap_sum = 0;
                for (size_t ti = 0; ti < K; ++ti) gap_sum += min_bit_gap_hub(missing[ti], h);
                int red = base_gap_sum - gap_sum;
                if (red >= 10) {
                    int sc = red * 18 - 24;
                    hcands.push_back(HubCand{h, sc, 2});
                    r2_hub_cands.push_back(HubCand{h, sc, 2});
                }
            }

            auto hub_cmp = [](const HubCand& a, const HubCand& b) {
                if (a.score != b.score) return a.score > b.score;
                return a.val < b.val;
            };
            std::sort(hcands.begin(), hcands.end(), hub_cmp);
            std::sort(r2_hub_cands.begin(), r2_hub_cands.end(), hub_cmp);

            // Build merged evaluation queue: top <= 12 general hubs + guaranteed top <= 6 2-op hubs from cr2!
            std::vector<HubCand> eval_hubs;
            eval_hubs.reserve(18);
            std::unordered_set<i64> seen_h;
            int r2_added = 0;
            for (const auto& hc : r2_hub_cands) {
                if (r2_added >= 6) break;
                if (seen_h.insert(hc.val).second) {
                    eval_hubs.push_back(hc);
                    ++r2_added;
                }
            }
            int gen_added = 0;
            for (const auto& hc : hcands) {
                if (gen_added >= 12) break;
                if (seen_h.insert(hc.val).second) {
                    eval_hubs.push_back(hc);
                    ++gen_added;
                }
            }
            std::sort(eval_hubs.begin(), eval_hubs.end(), hub_cmp);

            const int hub_beam_ms = boost_beam ? 45 : 25;
            const int hub_beam_w = boost_beam ? 300 : 220;

            for (const auto& hc : eval_hubs) {
                if (std::chrono::steady_clock::now() >= pass_deadline) break;

                std::vector<RepairStep> h_steps;
                int h_cost = cr2.lookup_steps(hc.val, h_steps);
                const int max_h_bud = max_new_ops + allow_slack - 1;
                if (h_cost > max_h_bud) {
                    if (!opts.enable_beam) continue;
                    int h_bud = std::min(6, std::max(0, max_new_ops - static_cast<int>(K)));
                    if (h_bud < 1) continue;
                    auto hdl = std::min(pass_deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(20));
                    if (!fast_beam_repair_target(p, d_base, hc.val, h_bud, 180, hdl, h_steps)) continue;
                    h_cost = static_cast<int>(h_steps.size());
                }
                if (h_cost > max_h_bud) continue;

                std::vector<DagNode> d_hub = d_base;
                if (!append_chain_to_dag(p, d_hub, h_steps)) continue;
                std::unordered_set<i64> hub_vals = cr2.base_set;
                for (size_t k = d_base.size(); k < d_hub.size(); ++k) hub_vals.insert(static_cast<i64>(d_hub[k].val));

                int used_new = static_cast<int>(d_hub.size() - d_base.size());
                bool ok_joint = (used_new <= max_new_ops + allow_slack);
                bool used_bridge = false;
                for (size_t ti = 0; ti < K && ok_joint; ++ti) {
                    i64 T = missing[ti];
                    if (hub_vals.count(T)) continue;
                    int rem_bud = (max_new_ops + allow_slack) - used_new;
                    if (rem_bud <= 0) { ok_joint = false; break; }

                    std::vector<RepairStep> best_st;
                    int best_c = rem_bud + 1;
                    bool ti_from_bridge = false;

                    // Check direct 1-op from hub h (or any newly added node)!
                    for (size_t u = d_base.size(); u < d_hub.size() && best_c > 1; ++u) {
                        i64 x = static_cast<i64>(d_hub[u].val);
                        if (T > x && hub_vals.count(T - x)) {
                            best_c = 1; best_st = {RepairStep{T, x, T - x, OP_ADD}}; break;
                        }
                        if (x > T && hub_vals.count(x - T)) {
                            best_c = 1; best_st = {RepairStep{T, x, x - T, OP_SUB}}; break;
                        }
                        if (static_cast<i128>(T) + x <= p.value_limit && hub_vals.count(T + x)) {
                            best_c = 1; best_st = {RepairStep{T, T + x, x, OP_SUB}}; break;
                        }
                        if (x > 1 && (T % x) == 0 && hub_vals.count(T / x)) {
                            best_c = 1; best_st = {RepairStep{T, x, T / x, OP_MUL}}; break;
                        }
                        if (x > 1 && static_cast<i128>(T) * x <= p.value_limit && hub_vals.count(T * x)) {
                            best_c = 1; best_st = {RepairStep{T, T * x, x, OP_DIV}}; break;
                        }
                    }

                    // Upgrade 3A + 4: 2-op bridge anchored on hub h & newly added intermediates!
                    if (best_c > 2 && rem_bud >= 2) {
                        std::vector<RepairStep> b2st;
                        int c2 = probe_2op_new_node_bridge(d_hub, d_base.size(), hub_vals, cr2,
                                                           T, p.value_limit, b2st);
                        if (c2 < best_c) {
                            best_c = c2;
                            best_st = std::move(b2st);
                            ti_from_bridge = true;
                        }
                    }

                    if (best_c > 2) {
                        std::vector<RepairStep> r2st, cln;
                        if (cr2.lookup_steps(T, r2st) < best_c) {
                            int c = finalize_and_verify_chain(hub_vals, T, p.value_limit, r2st, cln);
                            if (c < best_c) { best_c = c; best_st = std::move(cln); ti_from_bridge = false; }
                        }
                    }

                    if (best_c > 1 && opts.enable_beam) {
                        int b_bud = std::min(rem_bud, best_c - 1);
                        if (b_bud >= 1) {
                            auto tdl = std::min(pass_deadline,
                                                std::chrono::steady_clock::now() + std::chrono::milliseconds(hub_beam_ms));
                            std::vector<RepairStep> bsteps;
                            if (fast_beam_repair_target(p, d_hub, T, b_bud, hub_beam_w, tdl, bsteps)) {
                                if (static_cast<int>(bsteps.size()) < best_c) {
                                    best_c = static_cast<int>(bsteps.size());
                                    best_st = std::move(bsteps);
                                    ti_from_bridge = false;
                                }
                            }
                        }
                    }

                    if (best_c > rem_bud) { ok_joint = false; break; }
                    if (ti_from_bridge) used_bridge = true;
                    size_t prev_sz = d_hub.size();
                    if (!append_chain_to_dag(p, d_hub, best_st)) { ok_joint = false; break; }
                    for (size_t k = prev_sz; k < d_hub.size(); ++k) hub_vals.insert(static_cast<i64>(d_hub[k].val));
                    used_new += static_cast<int>(d_hub.size() - prev_sz);
                }

                if (ok_joint && try_commit_dag(d_hub, "hub_inject", true)) {
                    if (used_bridge) ++out.cluster_bridge_hits;
                    any_improved = true;
                    break;
                }
            }
        }
        return any_improved;
    };

    // Helper: Full GB-Scale Heavy-Leaf Massive Sweep (Round 0, or re-run after cluster wins)
    auto run_heavy_leaf_sweep = [&](bool full_r4, std::chrono::steady_clock::time_point sweep_dl) {
        for (int r0_part = 0; r0_part < 2; ++r0_part) {
            std::vector<DagNode> D_cur;
            DagInfo info;
            DagPressureProfile press;
            if (!refresh_state(D_cur, info, press) || info.targets.empty() ||
                std::chrono::steady_clock::now() >= sweep_dl) break;

            // Focus on real excl thresholds: ex >= 5 first; fall back to ex >= 4 / >= 3 on smaller puzzles
            int min_excl = (P_best.size() <= 90 || info.targets.size() <= 10) ? 3 : 4;
            std::vector<int> all_heavy_k;
            for (size_t k = 0; k < info.targets.size(); ++k) {
                if (info.excl_cost[k] >= min_excl && info.tnode[k] >= info.n_sv) {
                    all_heavy_k.push_back(static_cast<int>(k));
                }
            }
            if (all_heavy_k.empty()) break;

            bool split_halves = false;
            if (all_heavy_k.size() > 10) {
                std::vector<int> all_seeds;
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

            std::vector<DagNode> d_base;
            std::vector<i64> missing, kept;
            drop_nodes_and_prune(D_cur, info, drop_seeds, d_base, missing, kept);

            std::unordered_map<i64, int> t_excl;
            for (size_t k = 0; k < info.targets.size(); ++k) t_excl[info.targets[k]] = info.excl_cost[k];
            std::vector<i64> batch_targets = missing;
            std::vector<int> batch_budgets(missing.size());
            int max_b_bud = 0;
            for (size_t i = 0; i < missing.size(); ++i) {
                batch_budgets[i] = std::max(0, t_excl[missing[i]] - 1);
                max_b_bud = std::max(max_b_bud, batch_budgets[i]);
            }

            // Engine 1: Low-Pressure Value-DAG R_2 + Stratified E1_R3
            // Upgrade 1: Decoupled from R_4! Gated on eff_r3_cap > 0 (NOT eff_r4_cap) so --no-r4 keeps E1 R_3 active!
            std::vector<std::vector<DagChainCand>> e1_topk;
            if (opts.enable_engine1 && std::chrono::steady_clock::now() < sweep_dl) {
                const bool has_headroom = (!press.valid || press.peak_live < p.registers);
                size_t e1_r3_cap = 0;
                if (max_b_bud >= 5 && (has_headroom || !opts.enable_r4) && ws.plan.eff_r3_cap > 0) {
                    const size_t target_e1_r3 =
                        has_headroom
                            ? ((opts.time_per_puzzle >= 14.0) ? 16000000ULL : 10000000ULL)
                            : 8000000ULL;
                    const size_t max_e1_r3_by_ram = (ws.plan.table_budget_bytes / 2ULL) / 13ULL;
                    e1_r3_cap = std::min<size_t>(
                        ws.plan.eff_r3_cap,
                        std::min<size_t>(target_e1_r3, std::max<size_t>(4096ULL, max_e1_r3_by_ram)));
                }
                build_engine1_tables(p, d_base, &press, max_target, ws.plan.eff_r2_cap,
                                     e1_r3_cap, num_threads, ws, e1);
                out.max_e1_r3_entries = std::max(out.max_e1_r3_entries, ws.r4_size);
                auto dl1 = std::min(sweep_dl,
                                    std::chrono::steady_clock::now() + std::chrono::milliseconds(2200));
                run_engine1_mitm(p, batch_targets, batch_budgets, ws, e1, num_threads, 4, dl1, e1_topk,
                                 opts.enable_bal_r2r2);
                // When --no-r4 is active, release E1_R3 buffer before Engine 2 so peak RAM stays < 750 MB!
                if (!opts.enable_r4 && ws.r4_vals.capacity() > 0) {
                    ws.r4_vals.clear(); ws.r4_vals.shrink_to_fit();
                    ws.r4_r3idx.clear(); ws.r4_r3idx.shrink_to_fit();
                    ws.r4_opv.clear(); ws.r4_opv.shrink_to_fit();
                    ws.r4_size = 0;
                }
            }

            // Engine 2: Zero-Spill 45-Reg Lossless R_3 (<= 64M) + Stratified R_4 (<= 220M)
            std::vector<Engine2Cand> e2_best;
            std::vector<Instr> p_base;
            bool p_base_ok = false;
            const int e2_min_bud = opts.enable_engine1 ? 4 : 2;
            if (opts.enable_engine2 && max_b_bud >= e2_min_bud && std::chrono::steady_clock::now() < sweep_dl) {
                p_base_ok = build_p_base_for_kept(d_base, kept, p_base);
                size_t eff_r4_use = 0;
                if (opts.enable_r4 && full_r4 && max_b_bud >= 4 && ws.plan.eff_r4_cap > 0) {
                    if (opts.time_per_puzzle >= 18.0 || P_best.size() >= 220 || opts.r4_cap <= 8000000ULL) {
                        eff_r4_use = ws.plan.eff_r4_cap;
                    } else if (max_b_bud >= 5) {
                        eff_r4_use = std::min<size_t>(ws.plan.eff_r4_cap, 40000000ULL);
                    } else {
                        eff_r4_use = std::min<size_t>(ws.plan.eff_r4_cap, 16000000ULL);
                    }
                }
                if (p_base_ok &&
                    build_engine2_tables(p, p_base, max_target, ws.plan.eff_r3_cap, eff_r4_use,
                                         num_threads, ws, e2)) {
                    out.max_r3_entries = std::max(out.max_r3_entries, ws.table_size);
                    out.max_r4_entries = std::max(out.max_r4_entries, ws.r4_size);
                    auto dl2 = std::min(sweep_dl,
                                        std::chrono::steady_clock::now() +
                                            std::chrono::milliseconds(opts.time_per_puzzle >= 18.0 ? 5000 : 2200));
                    run_engine2_mitm(p, batch_targets, batch_budgets, ws, e2, num_threads, 4, dl2, e2_best);
                }
            }

            struct WinTarget { size_t bi; i64 T; int excl; int best_c; bool has_e1; bool has_e2; bool e2_r4; };
            std::vector<WinTarget> wins;
            for (size_t i = 0; i < batch_targets.size(); ++i) {
                int c1 = (i < e1_topk.size() && !e1_topk[i].empty()) ? e1_topk[i][0].cost : INF_INT;
                int c2 = (i < e2_best.size()) ? e2_best[i].cost : INF_INT;
                int bc = std::min(c1, c2);
                if (bc < t_excl[batch_targets[i]]) {
                    wins.push_back(WinTarget{i, batch_targets[i], t_excl[batch_targets[i]],
                                             bc, c1 < t_excl[batch_targets[i]],
                                             c2 < t_excl[batch_targets[i]],
                                             (i < e2_best.size() && e2_best[i].used_r4)});
                }
            }

            if (!wins.empty()) {
                // Direct zero-spill batch commit if all missing targets covered by Engine 2!
                if (opts.enable_engine2 && p_base_ok && e2_best.size() == batch_targets.size()) {
                    bool all_e2 = true, any_r4 = false;
                    size_t tot_e2 = p_base.size();
                    for (size_t i = 0; i < batch_targets.size(); ++i) {
                        if (e2_best[i].cost >= INF_INT) { all_e2 = false; break; }
                        tot_e2 += e2_best[i].instrs.size();
                        if (e2_best[i].used_r4) any_r4 = true;
                    }
                    if (all_e2 && tot_e2 < P_best.size()) {
                        std::vector<Instr> full_p = p_base;
                        full_p.reserve(tot_e2);
                        for (size_t i = 0; i < batch_targets.size(); ++i) {
                            full_p.insert(full_p.end(), e2_best[i].instrs.begin(), e2_best[i].instrs.end());
                        }
                        try_commit_prog(full_p, any_r4 ? "r4_hit" : "leaf_r3", false);
                    }
                }

                // Combined DAG commit via dag_scheduler v2
                std::sort(wins.begin(), wins.end(), [](const WinTarget& a, const WinTarget& b) {
                    int sa = a.excl - a.best_c, sb = b.excl - b.best_c;
                    if (sa != sb) return sa > sb;
                    return a.T < b.T;
                });
                {
                    std::vector<int> win_seeds;
                    for (const auto& w : wins) {
                        for (size_t k = 0; k < info.targets.size(); ++k) {
                            if (info.targets[k] == w.T && info.tnode[k] >= info.n_sv) win_seeds.push_back(info.tnode[k]);
                        }
                    }
                    std::vector<DagNode> d_win;
                    std::vector<i64> m_win, k_win;
                    drop_nodes_and_prune(D_cur, info, win_seeds, d_win, m_win, k_win);
                    bool ok_all = true, any_r4 = false, any_bal = false;
                    for (const auto& w : wins) {
                        int c1 = w.has_e1 ? e1_topk[w.bi][0].cost : INF_INT;
                        int c2 = w.has_e2 ? e2_best[w.bi].cost : INF_INT;
                        bool use_e2 = (c2 < c1) || (c2 == c1 && w.has_e2);
                        if (use_e2 && w.e2_r4) any_r4 = true;
                        if (!use_e2 && w.has_e1 && e1_topk[w.bi][0].used_bal_r2r2) any_bal = true;
                        const auto& steps = use_e2 ? e2_best[w.bi].steps : e1_topk[w.bi][0].steps;
                        if (!append_chain_to_dag(p, d_win, steps)) { ok_all = false; break; }
                    }
                    if (ok_all) try_commit_dag(d_win, any_r4 ? "r4_hit" : (any_bal ? "bal_r2r2" : "leaf_r3"), true);
                }

                // Per-target individual fallback (so 1 high-pressure target never blocks another win!)
                for (const auto& w : wins) {
                    if (std::chrono::steady_clock::now() >= sweep_dl) break;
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
                        const std::string tag2 = w.e2_r4 ? "r4_hit" : "leaf_r3";
                        std::vector<Instr> p_minus = backward_slice_program_for_targets(p, P_work, k_sub);
                        if (p_minus.size() + e2_best[w.bi].steps.size() < P_best.size()) {
                            std::vector<Instr> cand_p;
                            if (append_e2_steps_zero_spill(p, p_minus, {{w.T, e2_best[w.bi].steps}}, cand_p) &&
                                try_commit_prog(cand_p, tag2, false)) continue;
                        }
                        std::vector<DagNode> d_try = d_sub;
                        if (append_chain_to_dag(p, d_try, e2_best[w.bi].steps) && try_commit_dag(d_try, tag2, true)) {
                            continue;
                        }
                    }
                    if (w.has_e1) {
                        std::vector<Instr> p_minus = backward_slice_program_for_targets(p, P_work, k_sub);
                        for (const auto& cand : e1_topk[w.bi]) {
                            const std::string tag1 = cand.used_bal_r2r2 ? "bal_r2r2" : "leaf_r3";
                            if (p_minus.size() + cand.steps.size() < P_best.size()) {
                                std::vector<Instr> cand_p;
                                if (append_e2_steps_zero_spill(p, p_minus, {{w.T, cand.steps}}, cand_p) &&
                                    try_commit_prog(cand_p, tag1, false)) break;
                            }
                            std::vector<DagNode> d_try = d_sub;
                            if (append_chain_to_dag(p, d_try, cand.steps) && try_commit_dag(d_try, tag1, true)) {
                                break;
                            }
                        }
                    }
                }
            }
        }
    };

    // ========================================================================
    // Round 0: Internal 1-Exit Core Cone + Balanced (2+2) R2xR2 + Heavy-Leaf Sweep
    // ========================================================================
    std::vector<Instr> pending_neutral_kick;
    {
        const size_t r0_len_before = P_best.size();
        auto core0_dl = std::min(hard_deadline,
                                 start_tp + std::chrono::milliseconds(
                                     static_cast<int64_t>(std::min(4000.0, opts.time_per_puzzle * 250.0))));
        run_core_1exit_and_bal_r2r2_pass(core0_dl, pending_neutral_kick);

        auto r0_dl = std::min(hard_deadline,
                              start_tp + std::chrono::milliseconds(static_cast<int64_t>(opts.time_per_puzzle * 600.0)));
        run_heavy_leaf_sweep(true, r0_dl);

        // Neutral Core-Swap Kick (delta == 0) if Round 0 had 0 strict improvements & rounds >= 2!
        if (P_best.size() == r0_len_before && opts.rounds >= 2 &&
            !pending_neutral_kick.empty() && pending_neutral_kick.size() == P_best.size() &&
            verify_program_exact(p, pending_neutral_kick)) {
            u64 kh = hash_prog_vals(pending_neutral_kick);
            if (visited_work_hashes.insert(kh).second) {
                P_work = pending_neutral_kick;
                cur_work_hash = kh;
            }
            pending_neutral_kick.clear();
        }
    }

    // ========================================================================
    // Rounds 1..R: Alternating Joint fan=2..4 Cluster Ruin + Hub Injection AND
    //              Core-Cone Re-Sweep + Locked-Cluster Massive-MITM
    // ========================================================================
    const int num_rounds = std::max(0, opts.rounds);
    int last_imp_round = 0;
    int last_kick_round = -1;

    for (int r = 1; r <= num_rounds; ++r) {
        auto now_r = std::chrono::steady_clock::now();
        if (now_r >= hard_deadline || P_best.size() <= 1) break;
        if (r >= 3 && (r - last_imp_round) >= 2 && (r - last_kick_round) >= 2 &&
            std::chrono::duration<double>(now_r - start_tp).count() >= 2.0) {
            break;
        }
        const size_t len_before = P_best.size();

        if (r % 2 == 1) {
            // Odd Rounds: Supercharged Joint fan=2..4 Cluster Ruin + Multi-Target Hub Injection!
            const int64_t cl_ms =
                (opts.time_per_puzzle >= 14.0)
                    ? (r == 1 ? 4500 : 3500)
                    : ((!opts.enable_r4) ? (r == 1 ? 2800 : 2200) : 1800);
            const int max_cl = (!opts.enable_r4 || opts.time_per_puzzle >= 14.0)
                                   ? (r == 1 ? 10 : 8)
                                   : (r == 1 ? 8 : 6);
            auto cl_dl = std::min(hard_deadline,
                                  std::chrono::steady_clock::now() + std::chrono::milliseconds(cl_ms));
            if (run_fan234_cluster_pass(max_cl, r > 1, cl_dl)) {
                last_imp_round = r;
            }
        } else {
            // Even Rounds: Re-run Core-Cone + Balanced (2+2) if P_work changed, then Locked-Cluster MITM!
            if (cur_work_hash != last_core_work_hash && std::chrono::steady_clock::now() < hard_deadline) {
                auto core_r_dl = std::min(hard_deadline,
                                          std::chrono::steady_clock::now() + std::chrono::milliseconds(1500));
                std::vector<Instr> new_kick;
                if (run_core_1exit_and_bal_r2r2_pass(core_r_dl, new_kick)) {
                    last_imp_round = r;
                } else if (!new_kick.empty()) {
                    pending_neutral_kick = std::move(new_kick);
                }
            }

            std::vector<DagNode> D_cur;
            DagInfo info;
            DagPressureProfile press;
            if (!refresh_state(D_cur, info, press) || info.targets.empty()) break;

            // Pick a top fan=2..4 cluster OR locked target cone (2..6 targets) and hit it with E1/E2!
            std::vector<int> drop_seeds;
            auto clusters = enumerate_fan234_clusters(info, rng, true);
            if (!clusters.empty()) {
                size_t pick = std::min(clusters.size() - 1, static_cast<size_t>((r / 2) - 1));
                for (int tk : clusters[pick].target_indices) {
                    if (info.tnode[tk] >= info.n_sv) drop_seeds.push_back(info.tnode[tk]);
                }
            }
            if (drop_seeds.empty()) {
                // Fall back to locked target cone
                for (size_t k = 0; k < info.targets.size(); ++k) {
                    int nd = info.tnode[k];
                    if (nd >= info.n_sv && info.excl_cost[k] == 0 &&
                        info.node_aff_count[nd] >= 2 && info.node_aff_count[nd] <= 6) {
                        drop_seeds.push_back(nd);
                        break;
                    }
                }
            }
            if (drop_seeds.empty()) continue;

            std::vector<DagNode> d_base;
            std::vector<i64> missing, kept;
            drop_nodes_and_prune(D_cur, info, drop_seeds, d_base, missing, kept);
            const int removed_ops = static_cast<int>(D_cur.size() - d_base.size());
            if (missing.empty() || removed_ops <= 2) continue;

            const int avg_per_t = std::max(3, (removed_ops + static_cast<int>(missing.size()) - 1) /
                                                  static_cast<int>(missing.size()));
            const int e1_bud = std::min(std::min(7, avg_per_t + 1), removed_ops - 1);
            const int e2_bud = std::min(std::min(8, avg_per_t + 2), removed_ops - 1);
            std::vector<int> e1_budgets(missing.size(), e1_bud);
            std::vector<int> e2_budgets(missing.size(), e2_bud);

            std::vector<std::vector<DagChainCand>> e1_topk;
            if (opts.enable_engine1 && std::chrono::steady_clock::now() < hard_deadline) {
                build_engine1_tables(p, d_base, &press, max_target,
                                     std::min<size_t>(ws.plan.eff_r2_cap, 12000000ULL), 0,
                                     num_threads, ws, e1);
                auto dl1 = std::min(hard_deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(450));
                run_engine1_mitm(p, missing, e1_budgets, ws, e1, num_threads, 1, dl1, e1_topk,
                                 opts.enable_bal_r2r2);
            }

            std::vector<Engine2Cand> e2_best;
            std::vector<Instr> p_base;
            bool p_base_ok = false;
            if (opts.enable_engine2 && e2_bud >= 5 && std::chrono::steady_clock::now() < hard_deadline) {
                p_base_ok = build_p_base_for_kept(d_base, kept, p_base);
                size_t r3_sub = std::min<size_t>(ws.plan.eff_r3_cap, 32000000ULL);
                size_t r4_sub = (opts.enable_r4 && e2_bud >= 6 && opts.time_per_puzzle >= 18.0)
                                    ? std::min<size_t>(ws.plan.eff_r4_cap, 32000000ULL)
                                    : 0ULL;
                if (p_base_ok &&
                    build_engine2_tables(p, p_base, max_target, r3_sub, r4_sub, num_threads, ws, e2)) {
                    out.max_r3_entries = std::max(out.max_r3_entries, ws.table_size);
                    out.max_r4_entries = std::max(out.max_r4_entries, ws.r4_size);
                    auto dl2 = std::min(hard_deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(550));
                    run_engine2_mitm(p, missing, e2_budgets, ws, e2, num_threads, 1, dl2, e2_best);
                }
            }

            // Direct zero-spill Engine 2 commit if all targets in cluster solved!
            if (opts.enable_engine2 && p_base_ok && e2_best.size() == missing.size()) {
                bool all_e2 = true, any_r4 = false;
                size_t tot_len = p_base.size();
                for (size_t i = 0; i < missing.size(); ++i) {
                    if (e2_best[i].cost >= INF_INT) { all_e2 = false; break; }
                    tot_len += e2_best[i].instrs.size();
                    if (e2_best[i].used_r4) any_r4 = true;
                }
                if (all_e2 && tot_len < P_best.size()) {
                    std::vector<Instr> full_p = p_base;
                    for (size_t i = 0; i < missing.size(); ++i) {
                        full_p.insert(full_p.end(), e2_best[i].instrs.begin(), e2_best[i].instrs.end());
                    }
                    try_commit_prog(full_p, any_r4 ? "r4_hit" : "cluster_fan2", false);
                }
            }

            // Joint rebuild combining E1/E2 hits + immediate intermediate injection + fast beam!
            std::vector<size_t> order(missing.size());
            std::iota(order.begin(), order.end(), 0);
            auto best_mc = [&](size_t i) -> int {
                int c1 = (i < e1_topk.size() && !e1_topk[i].empty()) ? e1_topk[i][0].cost : INF_INT;
                int c2 = (i < e2_best.size()) ? e2_best[i].cost : INF_INT;
                return std::min(c1, c2);
            };
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                int ca = best_mc(a), cb = best_mc(b);
                if (ca != cb) return ca < cb;
                return missing[a] < missing[b];
            });

            std::vector<DagNode> d_cand = d_base;
            std::unordered_set<i64> cur_vals;
            for (const auto& dn : d_cand) cur_vals.insert(static_cast<i64>(dn.val));
            const int max_new_total = static_cast<int>(P_best.size()) -
                                      static_cast<int>(d_base.size() - p.starting_values.size()) - 1;
            int used_new = 0;
            bool ok_rebuild = true, any_r4 = false;
            for (size_t bi : order) {
                i64 T = missing[bi];
                if (cur_vals.count(T)) continue;
                int rem_bud = max_new_total - used_new;
                if (rem_bud <= 0) { ok_rebuild = false; break; }
                std::vector<RepairStep> best_st;
                int best_c = rem_bud + 1;
                bool picked_r4 = false;
                if (bi < e1_topk.size() && !e1_topk[bi].empty()) {
                    std::vector<RepairStep> cln;
                    int c = finalize_and_verify_chain(cur_vals, T, p.value_limit, e1_topk[bi][0].steps, cln);
                    if (c < best_c) { best_c = c; best_st = std::move(cln); picked_r4 = false; }
                }
                if (bi < e2_best.size() && e2_best[bi].cost < INF_INT) {
                    std::vector<RepairStep> cln;
                    int c = finalize_and_verify_chain(cur_vals, T, p.value_limit, e2_best[bi].steps, cln);
                    if (c < best_c) { best_c = c; best_st = std::move(cln); picked_r4 = e2_best[bi].used_r4; }
                }
                if (opts.enable_beam && best_c > rem_bud) {
                    auto bdl = std::min(hard_deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(40));
                    std::vector<RepairStep> bsteps;
                    if (fast_beam_repair_target(p, d_cand, T, rem_bud, std::min(opts.beam_w, 260), bdl, bsteps)) {
                        if (static_cast<int>(bsteps.size()) < best_c) {
                            best_c = static_cast<int>(bsteps.size());
                            best_st = std::move(bsteps);
                            picked_r4 = false;
                        }
                    }
                }
                if (best_c > rem_bud) { ok_rebuild = false; break; }
                if (picked_r4) any_r4 = true;
                size_t prev_sz = d_cand.size();
                if (!append_chain_to_dag(p, d_cand, best_st)) { ok_rebuild = false; break; }
                for (size_t k = prev_sz; k < d_cand.size(); ++k) cur_vals.insert(static_cast<i64>(d_cand[k].val));
                used_new += static_cast<int>(d_cand.size() - prev_sz);
            }
            if (ok_rebuild) try_commit_dag(d_cand, any_r4 ? "r4_hit" : "cluster_fan2", true);
        }

        if (P_best.size() < len_before) {
            last_imp_round = r;
            pending_neutral_kick.clear();
        } else if (r < num_rounds && num_rounds >= 2 &&
                   !pending_neutral_kick.empty() && pending_neutral_kick.size() == P_best.size() &&
                   verify_program_exact(p, pending_neutral_kick)) {
            u64 kh = hash_prog_vals(pending_neutral_kick);
            if (visited_work_hashes.insert(kh).second) {
                P_work = pending_neutral_kick;
                cur_work_hash = kh;
                last_kick_round = r;
            }
            pending_neutral_kick.clear();
        }
    }

    if (!verify_program_exact(p, P_best) || P_best.size() > input_prog.size()) {
        P_best = input_prog;
    }

    out.program = std::move(P_best);
    out.new_len = static_cast<int>(out.program.size());
    out.peak_ram_mb = std::max(get_process_peak_ram_mb(),
                               static_cast<double>(ws.peak_table_bytes) / (1024.0 * 1024.0));
    if (!opts.export_basins_path.empty()) {
        out.archived_basins = archive.finalize(p, out.program);
    }

    if (opts.debug_stats) {
        std::cerr << "[massive_mitm_gb] " << p.id << ": " << out.old_len << " -> " << out.new_len
                  << " | wins(leaf_r3=" << out.win_leaf_r3 << ",r4=" << out.win_r4_hit
                  << ",fan2=" << out.win_cluster_fan2 << ",hub=" << out.win_hub_inject
                  << ",ar=" << out.win_anchor_or_remat << ",core1=" << out.win_core_1exit
                  << ",bal22=" << out.win_bal_r2r2 << ")"
                  << " | r3=" << out.max_r3_entries << " r4=" << out.max_r4_entries
                  << " | ram=" << out.peak_ram_mb << "MB | basins=" << out.archived_basins.size() << "\n";
    }
    return out;
}

// ============================================================================
// 12. Strict JSONL Parser & Serializer + Main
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
        } else out.push_back(c);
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
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') v = v * 10ULL + static_cast<u64>(s[pos++] - '0');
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

    MmgbOpts opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--rounds" && i + 1 < argc) {
            opts.rounds = std::atoi(argv[++i]);
        } else if (arg == "--time-per-puzzle" && i + 1 < argc) {
            opts.time_per_puzzle = std::atof(argv[++i]);
        } else if (arg == "--max-ram-gb" && i + 1 < argc) {
            opts.max_ram_gb = std::atof(argv[++i]);
        } else if (arg == "--r2-cap" && i + 1 < argc) {
            opts.r2_cap = static_cast<size_t>(std::max<i64>(1024, std::atoll(argv[++i])));
        } else if (arg == "--r3-cap" && i + 1 < argc) {
            opts.r3_cap = static_cast<size_t>(std::max<i64>(1024, std::atoll(argv[++i])));
        } else if (arg == "--r4-cap" && i + 1 < argc) {
            opts.r4_cap = static_cast<size_t>(std::max<i64>(1024, std::atoll(argv[++i])));
        } else if (arg == "--beam-w" && i + 1 < argc) {
            opts.beam_w = std::max(32, std::atoi(argv[++i]));
        } else if (arg == "--threads" && i + 1 < argc) {
            opts.num_threads = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--seed" && i + 1 < argc) {
            opts.seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--export-basins" && i + 1 < argc) {
            opts.export_basins_path = argv[++i];
        } else if (arg == "--no-r4") {
            opts.enable_r4 = false;
        } else if (arg == "--no-cluster-ruin") {
            opts.enable_cluster_ruin = false;
        } else if (arg == "--no-core-1exit") {
            opts.enable_core_1exit = false;
        } else if (arg == "--no-bal-r2r2") {
            opts.enable_bal_r2r2 = false;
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

    int num_threads = 1;
#ifdef _OPENMP
    num_threads = (opts.num_threads > 0)
                      ? std::min(opts.num_threads, SharedGbWorkspace::MAX_THREADS)
                      : std::min(omp_get_max_threads(), SharedGbWorkspace::MAX_THREADS);
#endif

    const SafeMemPlan plan = compute_safe_mem_plan(opts, num_threads);

    const size_t N = puzzles.size();
    if (opts.test_roundtrip) {
        for (size_t idx = 0; idx < N; ++idx) {
            auto dag = lift_program_to_dag(puzzles[idx], input_progs[idx]);
            auto anchors = extract_chronological_anchor_values(puzzles[idx], input_progs[idx]);
            auto sr = schedule_dag_v2(puzzles[idx], dag, splitmix64(opts.seed ^ idx), true, false, 4, anchors, 64);
            std::string out = "{\"id\":\"" + escape_json_str(puzzles[idx].id) +
                              "\",\"valid\":" + (sr.valid ? "true" : "false") +
                              ",\"peak_live\":" + std::to_string(sr.peak_live) +
                              ",\"used_spill\":" + (sr.used_spill ? "true" : "false") +
                              ",\"used_anchor\":" + (sr.used_anchor ? "true" : "false") +
                              ",\"remat_clones\":" + std::to_string(sr.remat_clones) +
                              ",\"eff_r2_cap\":" + std::to_string(plan.eff_r2_cap) +
                              ",\"eff_r3_cap\":" + std::to_string(plan.eff_r3_cap) +
                              ",\"eff_r4_cap\":" + std::to_string(plan.eff_r4_cap) +
                              ",\"program\":" + serialize_program_json(sr.program) + "}\n";
            std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
        }
        std::cout.flush();
        return 0;
    }

    SharedGbWorkspace ws;
    ws.init(plan);

    std::ofstream bf;
    if (!opts.export_basins_path.empty()) {
        bf.open(opts.export_basins_path, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!bf.is_open()) {
            std::cerr << "Failed to open --export-basins file: " << opts.export_basins_path << "\n";
            return 1;
        }
    }

    char ram_buf[32];
    for (size_t idx = 0; idx < N; ++idx) {
        MmgbOutcome res = optimize_massive_mitm_gb(puzzles[idx], input_progs[idx], opts, ws, num_threads);

        if (bf.is_open()) {
            std::string bline;
            bline.reserve(2048);
            bline += "{\"id\":\"" + escape_json_str(puzzles[idx].id) + "\",\"basins\":[";
            for (size_t bi = 0; bi < res.archived_basins.size(); ++bi) {
                if (bi > 0) bline.push_back(',');
                bline += "{\"tag\":\"" + escape_json_str(res.archived_basins[bi].tag) +
                         "\",\"ops\":" + std::to_string(res.archived_basins[bi].ops) +
                         ",\"half_step\":" + std::to_string(res.archived_basins[bi].half_step) +
                         ",\"ft_step\":" + std::to_string(res.archived_basins[bi].ft_step) +
                         ",\"program\":" + serialize_program_json(res.archived_basins[bi].program) + "}";
            }
            bline += "]}\n";
            bf.write(bline.data(), static_cast<std::streamsize>(bline.size()));
        }

        std::snprintf(ram_buf, sizeof(ram_buf), "%.2f", res.peak_ram_mb);
        std::string out = "{\"id\":\"" + escape_json_str(puzzles[idx].id) +
                          "\",\"mmgb_wins\":{\"leaf_r3\":" + std::to_string(res.win_leaf_r3) +
                          ",\"r4_hit\":" + std::to_string(res.win_r4_hit) +
                          ",\"cluster_fan2\":" + std::to_string(res.win_cluster_fan2) +
                          ",\"hub_inject\":" + std::to_string(res.win_hub_inject) +
                          ",\"anchor_or_remat\":" + std::to_string(res.win_anchor_or_remat) +
                          ",\"core_1exit\":" + std::to_string(res.win_core_1exit) +
                          ",\"bal_r2r2\":" + std::to_string(res.win_bal_r2r2) +
                          "},\"r3_entries\":" + std::to_string(res.max_r3_entries) +
                          ",\"r4_entries\":" + std::to_string(res.max_r4_entries) +
                          ",\"e1_r3_entries\":" + std::to_string(res.max_e1_r3_entries) +
                          ",\"cluster_bridge_hits\":" + std::to_string(res.cluster_bridge_hits) +
                          ",\"eff_r3_cap\":" + std::to_string(plan.eff_r3_cap) +
                          ",\"eff_r4_cap\":" + std::to_string(plan.eff_r4_cap) +
                          ",\"peak_ram_mb\":" + std::string(ram_buf) +
                          ",\"archived_basins\":" + std::to_string(res.archived_basins.size()) +
                          ",\"program\":" + serialize_program_json(res.program) + "}\n";
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    if (bf.is_open()) bf.flush();
    std::cout.flush();
    return 0;
}
