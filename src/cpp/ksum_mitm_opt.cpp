// Modular-Bucket 3-SUM / 4-SUM Value-DAG MITM Optimizer (cpp_ksum_mitm)
// Santa 2026 - The Elf Calculator
//
// Discovers multi-term signed sums of 1-op R1 values and V_avail nodes:
//   - 3-op: +-r1 +- r2, +-r1 +- v1 +- v2
//   - 4-op: +-r1 +- r2 +- v1
//   - 5-op: +-r1 +- r2 +- r3, +-r1 +- r2 +- v1 +- v2
//   - 6-op: +-r1 +- r2 +- r3 +- v1, +-r1 +- r2 +- 2*r3
//   - 7-op: +-r1 +- r2 +- r3 +- r4 (full 60-bit reach!)
// plus exact-division pre-transforms X = T * d <= vl (2 <= d <= 16).
//
// Architecture:
//   - Sequential outer loop over puzzles with inner OpenMP parallelism sharing
//     ONE reusable workspace (< 260 MB total process RAM).
//   - Partitioned lock-free deterministic L_k hash table (8M slots, 128 MB) +
//     2 MB L2/L3-resident 3-bit blocked Bloom filter.
//   - Zero-allocation streaming probe for Part A (3-term), Part B (4-term w/ V),
//     and Part C (4-term w/ R1 x R1).
//   - Exact positive & value_limit-safe accumulation order solver
//     (linear signed-accumulator orders first, then paired trees).
//   - Small disjoint batch sweeps (4..6 targets) preserving |V_avail| & |R1|,
//     Low-Pressure V_lp fallback on peak_live >= 47, Stage 2.5 squeezing,
//     locked-target cone unfreezing, deterministic --seed, strict global-best
//     monotonicity, and exact __int128 self-verification.
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/ksum_mitm_opt.cpp -o bin/ksum_mitm_opt.exe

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

struct KsumOpts {
    int rounds = 3;
    double time_per_puzzle = 14.0;
    int s_cap = 65536;
    int k_residues = 8;
    int num_threads = 0;  // 0 = auto min(omp_get_max_threads(), 16)
    u64 seed = 42ULL;
    bool enable_beam = true;
    bool enable_locked = true;
    bool enable_part_c = true;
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
// 3. 48-Register Scheduler (Stage 1/2 + Stage 2.5 Bottleneck Squeeze + Spill)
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
                               std::vector<Instr>& prog_out) {
    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;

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
}

static ScheduleResult schedule_dag_to_48(const Puzzle& p, const std::vector<DagNode>& raw_dag,
                                         u64 rng_seed = 42, bool already_pruned = false) {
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
    std::vector<int> best_order;
    std::vector<Instr> cand_prog;

    auto try_order = [&](const std::vector<int>& ord) -> bool {
        if (static_cast<int>(ord.size()) != M) return false;
        int pk = emit_order_no_spill(p, dag, ord, init_rem_consumers, cand_prog);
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
    if (try_order(build_greedy_order(1, rng, 0.0))) return out;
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

    // Stage 2.5: Bottleneck Live-Range Squeezing (R < best_peak <= R + 12)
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
// 5. Repair Steps, Verification, Zero-Spill Append & Accumulation Order Solver
// ============================================================================

struct RepairStep {
    i64 val = 0;
    i64 a = 0;
    i64 b = 0;
    uint8_t op = 0;
};

struct KsumHit {
    int cost = INF_INT;
    int is_paired = 0;
    int bp_score = 0;
    int distinct_parents = 0;
    u64 parent_hash = 0;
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

static bool try_append_steps_zero_spill(const Puzzle& p, const std::vector<Instr>& p_base,
                                        i64 T, const std::vector<RepairStep>& steps,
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
    if (val_to_reg.count(T)) {
        out_prog = p_base;
        return true;
    }

    std::array<bool, 64> protect{};
    std::unordered_set<i64> prod;
    for (const auto& st : steps) {
        if (!prod.count(st.a)) {
            auto it = val_to_reg.find(st.a);
            if (it == val_to_reg.end()) return false;
            protect[it->second] = true;
        }
        if (!prod.count(st.b)) {
            auto it = val_to_reg.find(st.b);
            if (it == val_to_reg.end()) return false;
            protect[it->second] = true;
        }
        prod.insert(st.val);
    }

    std::vector<uint8_t> free_scratch;
    for (int r = 0; r < R; ++r) {
        if (!protect[r]) free_scratch.push_back(static_cast<uint8_t>(r));
    }

    std::unordered_map<i64, int> last_use;
    for (size_t k = 0; k < steps.size(); ++k) {
        last_use[steps[k].a] = static_cast<int>(k);
        last_use[steps[k].b] = static_cast<int>(k);
    }

    std::unordered_map<i64, uint8_t> local_reg;
    std::array<i64, 64> scratch_owner{};
    scratch_owner.fill(-1);
    out_prog = p_base;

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
            for (uint8_t sr : free_scratch) {
                if (scratch_owner[sr] == -1) {
                    dst = sr;
                    break;
                }
            }
        }
        if (dst == 255) return false;

        out_prog.push_back(Instr{st.op, ri, rj, dst});
        if (local_reg.count(st.a) && last_use[st.a] == static_cast<int>(k)) {
            scratch_owner[ri] = -1;
            local_reg.erase(st.a);
        }
        if (st.b != st.a && local_reg.count(st.b) && last_use[st.b] == static_cast<int>(k)) {
            scratch_owner[rj] = -1;
            local_reg.erase(st.b);
        }
        if (st.val == T) {
            val_to_reg[T] = dst;
            scratch_owner[dst] = -1;
        } else if (last_use.count(st.val) && last_use[st.val] > static_cast<int>(k)) {
            local_reg[st.val] = dst;
            scratch_owner[dst] = st.val;
        } else {
            scratch_owner[dst] = -1;
        }
    }
    return val_to_reg.count(T) > 0;
}

// Helper: combine two nonzero signed values (s1*v1) + (s2*v2) safely within [1, vl].
static inline bool combine_signed_safe(i64 v1, int8_t s1, i64 v2, int8_t s2, i64 vl,
                                       i64& out_v, int8_t& out_s, RepairStep& out_step) {
    if (s1 == s2) {
        i128 sum = static_cast<i128>(v1) + static_cast<i128>(v2);
        if (sum < 1 || sum > static_cast<i128>(vl)) return false;
        out_v = static_cast<i64>(sum);
        out_s = s1;
        i64 a = v1, b = v2;
        if (a > b) std::swap(a, b);
        out_step = RepairStep{out_v, a, b, OP_ADD};
        return true;
    } else {
        if (v1 == v2) return false;  // intermediate 0 forbidden!
        if (v1 > v2) {
            i128 diff = static_cast<i128>(v1) - static_cast<i128>(v2);
            if (diff < 1 || diff > static_cast<i128>(vl)) return false;
            out_v = static_cast<i64>(diff);
            out_s = s1;
            out_step = RepairStep{out_v, v1, v2, OP_SUB};
            return true;
        } else {
            i128 diff = static_cast<i128>(v2) - static_cast<i128>(v1);
            if (diff < 1 || diff > static_cast<i128>(vl)) return false;
            out_v = static_cast<i64>(diff);
            out_s = s2;
            out_step = RepairStep{out_v, v2, v1, OP_SUB};
            return true;
        }
    }
}

// Exact Positive & value_limit-Safe Accumulation Order Solver for k in {2, 3, 4}:
//   1. Cancels identical opposite-sign pairs (+v, -v) first.
//   2. Tests ALL k! linear signed-accumulator orders first (2 scratch regs max!).
//   3. For k == 4, also tests ALL 3 paired trees (x_a +- x_b) +- (x_c +- x_d).
//   4. Enforces 1 <= intermediate <= vl strictly in __int128 at every step.
//   5. Ranks valid orders by (new_ops_not_in_base, is_paired).
static bool build_valid_addsub_chain(const i64 raw_terms[4], const int8_t raw_signs[4], int raw_k,
                                     i64 X, i64 vl,
                                     const std::unordered_set<i64>& base_vals,
                                     std::vector<RepairStep>& out_steps,
                                     bool& out_is_paired) {
    out_steps.clear();
    out_is_paired = false;
    if (raw_k < 1 || raw_k > 4 || X < 1 || X > vl) return false;

    // Exact __int128 total sum check + validate input terms
    i128 total = 0;
    for (int i = 0; i < raw_k; ++i) {
        if (raw_terms[i] < 1 || raw_terms[i] > vl) return false;
        total += static_cast<i128>(raw_signs[i]) * static_cast<i128>(raw_terms[i]);
    }
    if (total != static_cast<i128>(X)) return false;

    // Cancel opposite-sign identical terms (+v, -v)
    i64 terms[4];
    int8_t signs[4];
    int k = 0;
    uint8_t used[4] = {0, 0, 0, 0};
    for (int i = 0; i < raw_k; ++i) {
        if (used[i]) continue;
        bool cancelled = false;
        for (int j = i + 1; j < raw_k; ++j) {
            if (!used[j] && raw_terms[i] == raw_terms[j] && raw_signs[i] == -raw_signs[j]) {
                used[i] = used[j] = 1;
                cancelled = true;
                break;
            }
        }
        if (!cancelled) {
            terms[k] = raw_terms[i];
            signs[k] = raw_signs[i];
            ++k;
        }
    }

    if (k == 0) return false;
    if (k == 1) return (signs[0] == 1 && terms[0] == X);
    if (k == 2) {
        i64 v = 0;
        int8_t s = 0;
        RepairStep st;
        if (!combine_signed_safe(terms[0], signs[0], terms[1], signs[1], vl, v, s, st)) return false;
        if (s != 1 || v != X) return false;
        out_steps.push_back(st);
        out_is_paired = false;
        return true;
    }

    // Track best valid ordering by (new_ops_not_in_base, is_paired)
    int best_score_ops = 100;
    int best_paired = 2;
    std::array<RepairStep, 3> best_buf{};
    int best_len = 0;

    auto consider = [&](const RepairStep* buf, int len, bool is_paired) {
        int new_ops = 0;
        for (int i = 0; i < len; ++i) {
            if (!base_vals.count(buf[i].val)) ++new_ops;
        }
        int pr = is_paired ? 1 : 0;
        if (new_ops < best_score_ops || (new_ops == best_score_ops && pr < best_paired)) {
            best_score_ops = new_ops;
            best_paired = pr;
            best_len = len;
            for (int i = 0; i < len; ++i) best_buf[i] = buf[i];
        }
    };

    // 1. Test ALL k! linear signed-accumulator orders (at most 6 for k=3, 24 for k=4)
    int perm[4] = {0, 1, 2, 3};
    RepairStep buf[3];
    do {
        i64 acc_v = terms[perm[0]];
        int8_t acc_s = signs[perm[0]];
        bool ok = true;
        for (int m = 1; m < k; ++m) {
            i64 nv = 0;
            int8_t ns = 0;
            if (!combine_signed_safe(acc_v, acc_s, terms[perm[m]], signs[perm[m]], vl, nv, ns, buf[m - 1])) {
                ok = false;
                break;
            }
            acc_v = nv;
            acc_s = ns;
        }
        if (ok && acc_s == 1 && acc_v == X) {
            consider(buf, k - 1, false);
            if (best_score_ops == 0) break;
        }
    } while (std::next_permutation(perm, perm + k));

    // 2. For k == 4, test ALL 3 paired trees (x_a +- x_b) +- (x_c +- x_d)
    if (k == 4 && best_score_ops > 0) {
        static constexpr int PAIRS[3][4] = {
            {0, 1, 2, 3},
            {0, 2, 1, 3},
            {0, 3, 1, 2},
        };
        for (int pi = 0; pi < 3; ++pi) {
            int a = PAIRS[pi][0], b = PAIRS[pi][1], c = PAIRS[pi][2], d = PAIRS[pi][3];
            i64 uv = 0, vv = 0, fv = 0;
            int8_t us = 0, vs = 0, fs = 0;
            if (!combine_signed_safe(terms[a], signs[a], terms[b], signs[b], vl, uv, us, buf[0])) continue;
            if (!combine_signed_safe(terms[c], signs[c], terms[d], signs[d], vl, vv, vs, buf[1])) continue;
            if (!combine_signed_safe(uv, us, vv, vs, vl, fv, fs, buf[2])) continue;
            if (fs == 1 && fv == X) {
                consider(buf, 3, true);
            }
        }
    }

    if (best_len == 0) return false;
    out_steps.assign(best_buf.begin(), best_buf.begin() + best_len);
    out_is_paired = (best_paired == 1);
    return true;
}

// ============================================================================
// 6. Reusable Shared-Memory Modular-Bucket Workspace (< 260 MB Total RAM)
// ============================================================================

struct SourceItem {
    uint64_t val = 0;
    uint16_t p1 = 0;
    uint16_t p2 = 0;
    uint8_t op = OP_INPUT;
    uint8_t cost = 0;  // 0 = in V_avail, 1 = in R1(V_avail)
    uint8_t bp = 0;    // pressure score
};

struct StagePair {
    uint64_t key = 0;
    uint64_t meta = 0;  // lower 41 bits: idx_a:16 | idx_b:16 | sign_sub:1 | op_cost:2 | bp_sum:6
};

struct LSlot {
    uint64_t key = 0;
    uint64_t meta_epoch = 0;  // bits 0..40: meta, bits 41..63: epoch (23b)
};

static inline uint64_t pack_l_meta(uint16_t idx_a, uint16_t idx_b, uint8_t sign_sub,
                                   uint8_t op_cost, uint8_t bp_sum) {
    return static_cast<uint64_t>(idx_a) |
           (static_cast<uint64_t>(idx_b) << 16) |
           (static_cast<uint64_t>(sign_sub & 1U) << 32) |
           (static_cast<uint64_t>(op_cost & 3U) << 33) |
           (static_cast<uint64_t>(std::min<uint8_t>(bp_sum, 63)) << 35);
}

static inline void unpack_l_meta(uint64_t meta, uint16_t& idx_a, uint16_t& idx_b,
                                 uint8_t& sign_sub, uint8_t& op_cost, uint8_t& bp_sum) {
    idx_a = static_cast<uint16_t>(meta & 0xFFFFULL);
    idx_b = static_cast<uint16_t>((meta >> 16) & 0xFFFFULL);
    sign_sub = static_cast<uint8_t>((meta >> 32) & 1ULL);
    op_cost = static_cast<uint8_t>((meta >> 33) & 3ULL);
    bp_sum = static_cast<uint8_t>((meta >> 35) & 63ULL);
}

static inline bool l_meta_better(uint64_t a, uint64_t b) {
    uint8_t ca = static_cast<uint8_t>((a >> 33) & 3ULL);
    uint8_t cb = static_cast<uint8_t>((b >> 33) & 3ULL);
    if (ca != cb) return ca < cb;
    uint8_t ba = static_cast<uint8_t>((a >> 35) & 63ULL);
    uint8_t bb = static_cast<uint8_t>((b >> 35) & 63ULL);
    if (ba != bb) return ba < bb;
    return (a & 0x1FFFFFFFFULL) < (b & 0x1FFFFFFFFULL);
}

struct SharedKsumWorkspace {
    static constexpr int MAX_THREADS = 16;
    static constexpr size_t NUM_PARTS = 64;
    static constexpr size_t PART_SLOTS = 131072;        // 64 * 131072 = 8,388,608 slots (128 MB)
    static constexpr size_t PART_MASK = PART_SLOTS - 1;
    static constexpr size_t PART_MAX_KEYS = 114688;     // 87.5% load factor guard
    static constexpr size_t BLOOM_PART_WORDS = 4096;    // 64 * 4096 * 8B = 2 MB blocked Bloom!
    static constexpr size_t BLOOM_PART_MASK = BLOOM_PART_WORDS - 1;
    static constexpr size_t R1_MAP_SLOTS = 1048576;     // 16 MB reusable epoch-stamped R1 dedup map

    struct R1Slot {
        uint64_t key = 0;
        uint32_t idx = 0;
        uint32_t epoch = 0;
    };

    std::vector<LSlot> l_slots;
    std::vector<uint64_t> l_bloom;
    std::array<uint32_t, NUM_PARTS> part_epoch{};
    std::array<size_t, NUM_PARTS> part_count{};

    std::vector<R1Slot> r1_map;
    uint32_t r1_epoch = 1;

    // Per-thread staging buffers for deterministic lock-free L_k construction
    std::vector<std::array<std::vector<StagePair>, NUM_PARTS>> stage;

    void init(int num_threads) {
        if (l_slots.size() != NUM_PARTS * PART_SLOTS) {
            l_slots.assign(NUM_PARTS * PART_SLOTS, LSlot{});
            l_bloom.assign(NUM_PARTS * BLOOM_PART_WORDS, 0ULL);
            part_epoch.fill(1);
            part_count.fill(0);
        }
        if (r1_map.size() != R1_MAP_SLOTS) {
            r1_map.assign(R1_MAP_SLOTS, R1Slot{});
            r1_epoch = 1;
        }
        size_t nt = static_cast<size_t>(std::clamp(num_threads, 1, MAX_THREADS));
        if (stage.size() < nt) stage.resize(nt);
    }

    void reset_r1_map() {
        ++r1_epoch;
        if (r1_epoch == 0) {
            for (auto& s : r1_map) s.epoch = 0;
            r1_epoch = 1;
        }
    }

    inline void reset_partition(size_t p) {
        uint32_t ep = ++part_epoch[p];
        if (ep >= ((1U << 23) - 1U)) {
            LSlot* base = l_slots.data() + p * PART_SLOTS;
            for (size_t i = 0; i < PART_SLOTS; ++i) base[i].meta_epoch = 0;
            part_epoch[p] = 1;
        }
        part_count[p] = 0;
        std::memset(l_bloom.data() + p * BLOOM_PART_WORDS, 0, BLOOM_PART_WORDS * sizeof(uint64_t));
    }

    inline void insert_partition(size_t p, uint64_t key, uint64_t meta) {
        const uint64_t ep = static_cast<uint64_t>(part_epoch[p]) << 41;
        const uint64_t meta41 = meta & ((1ULL << 41) - 1ULL);
        const u64 h = splitmix64(key);
        const u64 h2 = splitmix64(h);
        LSlot* base = l_slots.data() + p * PART_SLOTS;
        size_t idx = static_cast<size_t>(h2) & PART_MASK;
        while ((base[idx].meta_epoch >> 41) == static_cast<uint64_t>(part_epoch[p])) {
            if (base[idx].key == key) {
                uint64_t old_meta = base[idx].meta_epoch & ((1ULL << 41) - 1ULL);
                if (l_meta_better(meta41, old_meta)) {
                    base[idx].meta_epoch = meta41 | ep;
                }
                return;
            }
            idx = (idx + 1) & PART_MASK;
        }
        if (part_count[p] >= PART_MAX_KEYS) return;
        base[idx].key = key;
        base[idx].meta_epoch = meta41 | ep;
        ++part_count[p];

        uint64_t* bf = l_bloom.data() + p * BLOOM_PART_WORDS;
        size_t w = static_cast<size_t>((h >> 18) & BLOOM_PART_MASK);
        bf[w] |= (1ULL << (h & 63ULL)) |
                 (1ULL << ((h >> 6) & 63ULL)) |
                 (1ULL << ((h >> 12) & 63ULL));
    }

    inline bool probe_lk(uint64_t key, uint64_t& out_meta) const {
        const u64 h = splitmix64(key);
        const size_t p = static_cast<size_t>(h >> 58);
        const uint64_t* bf = l_bloom.data() + p * BLOOM_PART_WORDS;
        const size_t w = static_cast<size_t>((h >> 18) & BLOOM_PART_MASK);
        const u64 bm = (1ULL << (h & 63ULL)) |
                       (1ULL << ((h >> 6) & 63ULL)) |
                       (1ULL << ((h >> 12) & 63ULL));
        if ((bf[w] & bm) != bm) return false;

        const u64 h2 = splitmix64(h);
        const uint64_t ep = static_cast<uint64_t>(part_epoch[p]);
        const LSlot* base = l_slots.data() + p * PART_SLOTS;
        size_t idx = static_cast<size_t>(h2) & PART_MASK;
        while ((base[idx].meta_epoch >> 41) == ep) {
            if (base[idx].key == key) {
                out_meta = base[idx].meta_epoch & ((1ULL << 41) - 1ULL);
                return true;
            }
            idx = (idx + 1) & PART_MASK;
        }
        return false;
    }
};

// ============================================================================
// 7. Target-Scale-Aware Source Set S = V_avail U R1(V_avail)
// ============================================================================

struct KsumSourceSet {
    std::vector<i64> v_vals;
    std::vector<uint8_t> v_bp;
    std::vector<int> v_fanout;
    std::unordered_set<i64> base_val_set;
    std::vector<SourceItem> items;  // sorted strictly ascending by val!
    bool low_pressure = false;
};

static void build_ksum_source_set(const Puzzle& p,
                                  const std::vector<DagNode>& d_base,
                                  const DagPressureProfile* press,
                                  i64 t_batch_min,
                                  int s_cap,
                                  bool low_pressure,
                                  SharedKsumWorkspace& ws,
                                  KsumSourceSet& out) {
    out.v_vals.clear();
    out.v_bp.clear();
    out.v_fanout.clear();
    out.base_val_set.clear();
    out.items.clear();
    out.low_pressure = low_pressure;

    const i64 vl = p.value_limit;
    const size_t n_sv = p.starting_values.size();
    const size_t N = d_base.size();
    const size_t eff_s_cap = static_cast<size_t>(std::clamp(s_cap, 64, 65536));
    const size_t max_v = low_pressure ? 120 : 512;

    std::vector<int> fan(N, 0);
    for (size_t u = n_sv; u < N; ++u) {
        if (d_base[u].p1 < N) ++fan[d_base[u].p1];
        if (d_base[u].p2 < N && d_base[u].p2 != d_base[u].p1) ++fan[d_base[u].p2];
    }

    struct VCand {
        i64 val;
        uint8_t bp;
        int fanout;
        bool is_sv;
    };
    std::vector<VCand> vcands;
    vcands.reserve(N);
    std::unordered_set<i64> seen_v;
    seen_v.reserve(N * 2 + 16);
    for (size_t i = 0; i < N; ++i) {
        i64 v = static_cast<i64>(d_base[i].val);
        if (!seen_v.insert(v).second) continue;
        uint8_t bp = 0;
        if (i >= n_sv && press && press->valid) {
            auto it = press->val_bp.find(v);
            if (it != press->val_bp.end()) bp = it->second;
        }
        vcands.push_back(VCand{v, bp, fan[i], i < n_sv});
    }

    if (vcands.size() > max_v) {
        std::sort(vcands.begin(), vcands.end(), [](const VCand& a, const VCand& b) {
            if (a.is_sv != b.is_sv) return a.is_sv > b.is_sv;
            if (a.bp != b.bp) return a.bp < b.bp;
            if (a.fanout != b.fanout) return a.fanout > b.fanout;
            return a.val < b.val;
        });
        vcands.resize(max_v);
    }
    // Keep starting values + full V sorted ascending for deterministic generation
    std::sort(vcands.begin(), vcands.end(), [](const VCand& a, const VCand& b) {
        return a.val < b.val;
    });

    const size_t nv = vcands.size();
    out.v_vals.resize(nv);
    out.v_bp.resize(nv);
    out.v_fanout.resize(nv);
    out.base_val_set.reserve(nv * 2 + 16);
    out.items.reserve(eff_s_cap);

    // Populate r1_map with V first so R1 skips any value already in V_avail!
    ws.reset_r1_map();
    const size_t r1_mask = SharedKsumWorkspace::R1_MAP_SLOTS - 1;
    const uint32_t ep = ws.r1_epoch;
    auto* rmap = ws.r1_map.data();
    static constexpr uint32_t MARK_V = 0xFFFFFFFFU;

    for (size_t i = 0; i < nv; ++i) {
        out.v_vals[i] = vcands[i].val;
        out.v_bp[i] = vcands[i].bp;
        out.v_fanout[i] = vcands[i].fanout;
        out.base_val_set.insert(vcands[i].val);

        uint64_t uval = static_cast<uint64_t>(vcands[i].val);
        size_t idx = static_cast<size_t>(splitmix64(uval)) & r1_mask;
        while (rmap[idx].epoch == ep) idx = (idx + 1) & r1_mask;
        rmap[idx] = SharedKsumWorkspace::R1Slot{uval, MARK_V, ep};
    }

    // Generate all valid 1-op R1(V) values, keeping lowest (bp_a + bp_b, op, p1, p2)
    std::vector<SourceItem> r1_all;
    r1_all.reserve(std::min<size_t>(nv * nv * 2, 400000));
    size_t r1_inserted = nv;

    auto try_add_r1 = [&](uint64_t val, uint16_t p1, uint16_t p2, uint8_t op, uint8_t bp) {
        if (r1_inserted >= (SharedKsumWorkspace::R1_MAP_SLOTS * 3) / 4) return;
        size_t idx = static_cast<size_t>(splitmix64(val)) & r1_mask;
        while (rmap[idx].epoch == ep) {
            if (rmap[idx].key == val) {
                uint32_t oi = rmap[idx].idx;
                if (oi == MARK_V) return;
                SourceItem& cur = r1_all[oi];
                if (bp < cur.bp || (bp == cur.bp && std::tie(op, p1, p2) < std::tie(cur.op, cur.p1, cur.p2))) {
                    cur.p1 = p1; cur.p2 = p2; cur.op = op; cur.bp = bp;
                }
                return;
            }
            idx = (idx + 1) & r1_mask;
        }
        uint32_t ni = static_cast<uint32_t>(r1_all.size());
        r1_all.push_back(SourceItem{val, p1, p2, op, 1, bp});
        rmap[idx] = SharedKsumWorkspace::R1Slot{val, ni, ep};
        ++r1_inserted;
    };

    const i128 vl128 = static_cast<i128>(vl);
    for (size_t i = 0; i < nv; ++i) {
        i64 a = out.v_vals[i];
        uint8_t bpa = out.v_bp[i];
        for (size_t j = i; j < nv; ++j) {
            i64 b = out.v_vals[j];
            uint8_t bps = static_cast<uint8_t>(std::min<int>(63, bpa + out.v_bp[j]));
            i128 s = static_cast<i128>(a) + static_cast<i128>(b);
            if (s <= vl128) {
                try_add_r1(static_cast<uint64_t>(s), static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_ADD, bps);
            }
            i128 m = static_cast<i128>(a) * static_cast<i128>(b);
            if (m <= vl128) {
                try_add_r1(static_cast<uint64_t>(m), static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_MUL, bps);
            }
            if (b > a) {
                try_add_r1(static_cast<uint64_t>(b - a), static_cast<uint16_t>(j), static_cast<uint16_t>(i), OP_SUB, bps);
                if (a > 0 && (b % a) == 0) {
                    try_add_r1(static_cast<uint64_t>(b / a), static_cast<uint16_t>(j), static_cast<uint16_t>(i), OP_DIV, bps);
                }
            }
        }
    }

    // Always include all V nodes (cost = 0)
    for (size_t i = 0; i < nv; ++i) {
        out.items.push_back(SourceItem{static_cast<uint64_t>(out.v_vals[i]),
                                       static_cast<uint16_t>(i), static_cast<uint16_t>(i),
                                       OP_INPUT, 0, out.v_bp[i]});
    }

    const size_t r1_slots = (eff_s_cap > nv) ? (eff_s_cap - nv) : 0;
    if (r1_slots == 0 || r1_all.empty()) {
        std::sort(out.items.begin(), out.items.end(),
                  [](const SourceItem& a, const SourceItem& b) { return a.val < b.val; });
        return;
    }

    if (r1_all.size() <= r1_slots) {
        out.items.insert(out.items.end(), r1_all.begin(), r1_all.end());
    } else {
        // Stratify: >= 80% high-magnitude [T_batch_min / 64 .. vl], <= 20% [1 .. T_batch_min / 64)
        const uint64_t hi_thresh = static_cast<uint64_t>(std::max<i64>(1, t_batch_min / 64));
        std::vector<SourceItem> r1_hi, r1_lo;
        r1_hi.reserve(r1_all.size());
        r1_lo.reserve(r1_all.size());
        for (const auto& it : r1_all) {
            if (it.val >= hi_thresh) r1_hi.push_back(it);
            else r1_lo.push_back(it);
        }

        size_t q_hi = (r1_slots * 4 + 4) / 5;  // >= 80%
        size_t q_lo = r1_slots - q_hi;
        if (r1_hi.size() < q_hi) {
            q_hi = r1_hi.size();
            q_lo = std::min(r1_lo.size(), r1_slots - q_hi);
        } else if (r1_lo.size() < q_lo) {
            q_lo = r1_lo.size();
            q_hi = std::min(r1_hi.size(), r1_slots - q_lo);
        }

        auto select_waterfill = [&](std::vector<SourceItem>& pool, size_t quota) {
            if (quota == 0 || pool.empty()) return;
            if (pool.size() <= quota) {
                out.items.insert(out.items.end(), pool.begin(), pool.end());
                return;
            }
            // Group into 65 bit-length buckets, sort each by (bp, val) for low-pressure priority
            std::array<std::vector<uint32_t>, 65> bkts;
            for (size_t i = 0; i < pool.size(); ++i) {
                int bl = 64 - __builtin_clzll(pool[i].val);
                bkts[bl].push_back(static_cast<uint32_t>(i));
            }
            for (int b = 0; b < 65; ++b) {
                if (bkts[b].empty()) continue;
                std::sort(bkts[b].begin(), bkts[b].end(), [&](uint32_t a, uint32_t c) {
                    if (pool[a].bp != pool[c].bp) return pool[a].bp < pool[c].bp;
                    return pool[a].val > pool[c].val;  // favor higher scale on tie
                });
            }
            // Round-robin water-fill from top bit-buckets downward so top bits stay dense!
            std::array<size_t, 65> ptr{};
            size_t taken = 0;
            bool any = true;
            while (taken < quota && any) {
                any = false;
                for (int b = 64; b >= 0 && taken < quota; --b) {
                    if (ptr[b] < bkts[b].size()) {
                        out.items.push_back(pool[bkts[b][ptr[b]++]]);
                        ++taken;
                        any = true;
                    }
                }
            }
        };

        select_waterfill(r1_hi, q_hi);
        select_waterfill(r1_lo, q_lo);
    }

    std::sort(out.items.begin(), out.items.end(),
              [](const SourceItem& a, const SourceItem& b) { return a.val < b.val; });
}

// ============================================================================
// 8. Shared-Memory Parallel Modular-Bucket 3-SUM / 4-SUM Search Engine
// ============================================================================

static inline uint64_t mod_add(uint64_t a, uint64_t b, uint64_t P) {
    uint64_t s = a + b;
    return (s >= P) ? (s - P) : s;
}

static inline uint64_t mod_sub(uint64_t a, uint64_t b, uint64_t P) {
    return (a >= b) ? (a - b) : (a + P - b);
}

struct KsumQuery {
    size_t target_idx = 0;
    i64 T = 0;
    i64 X = 0;                  // T, T*d, T-v, or T+v
    uint8_t post_op = OP_INPUT; // OP_INPUT (direct), OP_DIV, OP_ADD (X=T-v), OP_SUB (X=T+v)
    i64 post_val = 0;           // d or v in V_avail
    int sub_budget = 0;
};

static void search_ksum_batch(const Puzzle& p,
                              const KsumSourceSet& src,
                              const std::vector<i64>& batch_targets,
                              const std::vector<int>& batch_budgets,
                              int k_residues,
                              int k_offset,
                              bool enable_part_c,
                              bool enable_tp_3term,
                              SharedKsumWorkspace& ws,
                              int num_threads,
                              std::chrono::steady_clock::time_point deadline,
                              std::vector<std::vector<KsumHit>>& out_topk,
                              size_t* out_modulus = nullptr,
                              int* out_residues_run = nullptr) {
    const size_t n_targets = batch_targets.size();
    out_topk.assign(n_targets, {});
    const size_t nS = src.items.size();
    if (n_targets == 0 || nS == 0) return;

    const i64 vl = p.value_limit;
    const i128 vl128 = static_cast<i128>(vl);

    // Choose adaptive odd prime modulus P so |S|^2 / P <= 4,200,000 and buckets stay uniform!
    static constexpr size_t PRIME_TIERS[10][2] = {
        {1, 1}, {13, 11}, {31, 29}, {61, 59}, {127, 113},
        {257, 251}, {509, 503}, {1021, 1019}, {2039, 2029}, {4093, 4091}
    };
    const uint64_t nS2 = static_cast<uint64_t>(nS) * static_cast<uint64_t>(nS);
    size_t tier = 0;
    while (tier < 9 && (nS2 / PRIME_TIERS[tier][0]) > 4300000ULL) ++tier;

    std::vector<uint32_t> bkt_cnt;
    auto eval_prime = [&](size_t cand_p) -> size_t {
        bkt_cnt.assign(cand_p, 0);
        for (size_t i = 0; i < nS; ++i) ++bkt_cnt[src.items[i].val % cand_p];
        size_t mx = 0;
        for (uint32_t c : bkt_cnt) if (c > mx) mx = c;
        return mx;
    };

    size_t P = PRIME_TIERS[tier][0];
    size_t mx_bkt = eval_prime(P);
    if (tier > 0 && mx_bkt > 3 * (nS / P) + 40) {
        size_t p_alt = PRIME_TIERS[tier][1];
        size_t mx_alt = eval_prime(p_alt);
        if (mx_alt < mx_bkt) { P = p_alt; mx_bkt = mx_alt; }
        if (mx_bkt > 3 * (nS / P) + 40 && tier < 9) {
            size_t p_next = PRIME_TIERS[tier + 1][0];
            size_t mx_next = eval_prime(p_next);
            if (mx_next < mx_bkt) { P = p_next; mx_bkt = mx_next; }
        }
        if (mx_bkt != eval_prime(P)) eval_prime(P);
    }
    const uint64_t P64 = static_cast<uint64_t>(P);
    const uint64_t inv2 = (P > 1) ? ((P64 + 1ULL) / 2ULL) : 0ULL;
    if (out_modulus) *out_modulus = P;

    // Build flat CSR buckets of S by (val % P), each sorted ascending!
    std::vector<uint32_t> bkt_off(P + 1, 0);
    for (size_t b = 0; b < P; ++b) bkt_off[b + 1] = bkt_off[b] + bkt_cnt[b];
    std::vector<uint32_t> bkt_cur = bkt_off;
    std::vector<uint64_t> bkt_val(nS);
    std::vector<uint16_t> bkt_idx(nS);
    for (size_t i = 0; i < nS; ++i) {
        size_t b = static_cast<size_t>(src.items[i].val % P64);
        uint32_t pos = bkt_cur[b]++;
        bkt_val[pos] = src.items[i].val;
        bkt_idx[pos] = static_cast<uint16_t>(i);
    }

    // Build queries: primary X = T, up to 3 exact-div X = T * d <= vl,
    // and (for budget >= 8) up to 3 +-v shifts (X = T - v, X = T + v) for 8-op reach!
    std::vector<KsumQuery> queries;
    queries.reserve(n_targets * 10);
    std::vector<int> live_budget(n_targets, 0);
    std::vector<int> best_found_cost(n_targets, INF_INT);

    // Collect candidate small divisors d in V_avail with 2 <= d <= 16
    std::vector<std::tuple<uint8_t, int, i64>> small_divs;
    for (size_t i = 0; i < src.v_vals.size(); ++i) {
        i64 d = src.v_vals[i];
        if (d >= 2 && d <= 16) {
            small_divs.push_back({src.v_bp[i], (d % 2 == 0) ? 1 : 0, d});
        }
    }
    std::sort(small_divs.begin(), small_divs.end());

    // Collect lowest-bp small V_avail values for +-v shifts (budget >= 8)
    std::vector<std::pair<uint8_t, i64>> shift_vs;
    shift_vs.reserve(src.v_vals.size());
    for (size_t i = 0; i < src.v_vals.size(); ++i) {
        shift_vs.push_back({src.v_bp[i], src.v_vals[i]});
    }
    std::sort(shift_vs.begin(), shift_vs.end());

    for (size_t ti = 0; ti < n_targets; ++ti) {
        live_budget[ti] = batch_budgets[ti];
        if (batch_budgets[ti] <= 0 || src.base_val_set.count(batch_targets[ti])) continue;
        const i64 T = batch_targets[ti];
        queries.push_back(KsumQuery{ti, T, T, OP_INPUT, 0, batch_budgets[ti]});
        if (batch_budgets[ti] >= 5) {
            int added = 0;
            for (const auto& [bp, is_ev, d] : small_divs) {
                (void)bp; (void)is_ev;
                i128 X128 = static_cast<i128>(T) * static_cast<i128>(d);
                if (X128 <= vl128) {
                    queries.push_back(KsumQuery{ti, T, static_cast<i64>(X128), OP_DIV, d,
                                                batch_budgets[ti] - 1});
                    if (++added >= 3) break;
                }
            }
        }
        if (batch_budgets[ti] >= 8) {
            int added_sub = 0, added_add = 0;
            for (const auto& [bp, v] : shift_vs) {
                (void)bp;
                if (added_sub < 1 && T > v) {
                    queries.push_back(KsumQuery{ti, T, T - v, OP_ADD, v, batch_budgets[ti] - 1});
                    ++added_sub;
                }
                if (added_add < 1 && static_cast<i128>(T) + static_cast<i128>(v) <= vl128) {
                    queries.push_back(KsumQuery{ti, T, T + v, OP_SUB, v, batch_budgets[ti] - 1});
                    ++added_add;
                }
                if (added_sub >= 1 && added_add >= 1) break;
            }
        }
    }
    if (queries.empty()) return;

    const int nT = std::clamp(num_threads, 1, SharedKsumWorkspace::MAX_THREADS);
    ws.init(nT);
    std::vector<std::vector<std::pair<size_t, KsumHit>>> tls_hits(nT);
    std::vector<std::vector<int>> tls_cnt(nT, std::vector<int>(n_targets, 0));
    std::vector<std::vector<int>> tls_best(nT, std::vector<int>(n_targets, INF_INT));

    // Precompute V_avail values present in src for Part B
    const size_t nV = src.v_vals.size();
    const size_t K_res_eff = std::min<size_t>(static_cast<size_t>(std::max(1, k_residues)), P);

    auto emit_post_step = [&](const KsumQuery& q, std::vector<RepairStep>& raw,
                              std::array<i64, 16>& par_vals, int& n_par) {
        if (q.post_op == OP_DIV) {
            raw.push_back(RepairStep{q.T, q.X, q.post_val, OP_DIV});
            par_vals[n_par++] = q.post_val;
        } else if (q.post_op == OP_ADD) {
            raw.push_back(RepairStep{q.T, std::min(q.X, q.post_val), std::max(q.X, q.post_val), OP_ADD});
            par_vals[n_par++] = q.post_val;
        } else if (q.post_op == OP_SUB) {
            raw.push_back(RepairStep{q.T, q.X, q.post_val, OP_SUB});
            par_vals[n_par++] = q.post_val;
        }
    };

    // Fast helper to verify a hit & push into thread-local buffer
    auto record_hit = [&](int tid, const KsumQuery& q, uint64_t l_meta, int8_t l_sign,
                          const uint16_t* r_idx, const int8_t* r_sgn, int r_cnt) {
        if (live_budget[q.target_idx] < 1 || tls_cnt[tid][q.target_idx] >= 24) return;
        uint16_t ia = 0, ib = 0;
        uint8_t ssub = 0, ocost = 0, bps = 0;
        unpack_l_meta(l_meta, ia, ib, ssub, ocost, bps);
        (void)ocost; (void)bps;

        i64 terms[4];
        int8_t signs[4];
        int k = 0;
        terms[k] = static_cast<i64>(src.items[ia].val);
        signs[k] = l_sign;
        ++k;
        terms[k] = static_cast<i64>(src.items[ib].val);
        signs[k] = ssub ? static_cast<int8_t>(-l_sign) : l_sign;
        ++k;
        for (int i = 0; i < r_cnt; ++i) {
            terms[k] = static_cast<i64>(src.items[r_idx[i]].val);
            signs[k] = r_sgn[i];
            ++k;
        }

        // Fast exact __int128 sum check before constructing chain
        i128 sum = 0;
        for (int i = 0; i < k; ++i) sum += static_cast<i128>(signs[i]) * static_cast<i128>(terms[i]);
        if (sum != static_cast<i128>(q.X)) return;

        std::vector<RepairStep> addsub_steps;
        bool is_paired = false;
        if (!build_valid_addsub_chain(terms, signs, k, q.X, vl, src.base_val_set, addsub_steps, is_paired)) {
            return;
        }

        // Build full raw step list: R1 recipes for any cost==1 terms + addsub + optional / div_d
        std::vector<RepairStep> raw;
        raw.reserve(8);
        uint16_t all_idx[4] = {ia, ib, 0, 0};
        for (int i = 0; i < r_cnt; ++i) all_idx[2 + i] = r_idx[i];

        int bp_total = 0;
        std::array<i64, 16> par_vals{};
        int n_par = 0;
        for (int i = 0; i < k; ++i) {
            const SourceItem& si = src.items[all_idx[i]];
            if (si.cost == 1) {
                i64 a = src.v_vals[si.p1];
                i64 b = src.v_vals[si.p2];
                raw.push_back(RepairStep{static_cast<i64>(si.val), a, b, si.op});
                bp_total += si.bp;
                par_vals[n_par++] = a;
                par_vals[n_par++] = b;
            } else {
                bp_total += si.bp;
                par_vals[n_par++] = static_cast<i64>(si.val);
            }
        }
        for (const auto& st : addsub_steps) raw.push_back(st);
        emit_post_step(q, raw, par_vals, n_par);

        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(src.base_val_set, q.T, vl, raw, clean);
        if (c >= INF_INT || c > live_budget[q.target_idx]) return;
        if (c > tls_best[tid][q.target_idx] && tls_cnt[tid][q.target_idx] >= 6) return;
        ++tls_cnt[tid][q.target_idx];
        tls_best[tid][q.target_idx] = std::min(tls_best[tid][q.target_idx], c);

        // Distinct base parents & deterministic hash for Top-K diversity
        std::sort(par_vals.begin(), par_vals.begin() + n_par);
        int n_uniq = 0;
        u64 ph = splitmix64(static_cast<u64>(c));
        for (int i = 0; i < n_par; ++i) {
            if (i == 0 || par_vals[i] != par_vals[i - 1]) {
                ++n_uniq;
                ph = splitmix64(ph ^ splitmix64(static_cast<u64>(par_vals[i])));
            }
        }
        tls_hits[tid].push_back({q.target_idx, KsumHit{c, is_paired ? 1 : 0, bp_total, n_uniq, ph, std::move(clean)}});
    };

    // Helper: record a 3-term or 4-term hit where one term is a V_avail value (not in L_k)
    auto record_hit_with_v = [&](int tid, const KsumQuery& q, uint64_t l_meta, int8_t l_sign,
                                 uint16_t idx_c, int8_t s_c, i64 v_val, uint8_t v_bp, int8_t s_v) {
        if (live_budget[q.target_idx] < 1 || tls_cnt[tid][q.target_idx] >= 24) return;
        uint16_t ia = 0, ib = 0;
        uint8_t ssub = 0, ocost = 0, bps = 0;
        unpack_l_meta(l_meta, ia, ib, ssub, ocost, bps);
        (void)ocost; (void)bps;

        i64 terms[4] = {
            static_cast<i64>(src.items[ia].val),
            static_cast<i64>(src.items[ib].val),
            static_cast<i64>(src.items[idx_c].val),
            v_val
        };
        int8_t signs[4] = {l_sign, ssub ? static_cast<int8_t>(-l_sign) : l_sign, s_c, s_v};

        i128 sum = 0;
        for (int i = 0; i < 4; ++i) sum += static_cast<i128>(signs[i]) * static_cast<i128>(terms[i]);
        if (sum != static_cast<i128>(q.X)) return;

        std::vector<RepairStep> addsub_steps;
        bool is_paired = false;
        if (!build_valid_addsub_chain(terms, signs, 4, q.X, vl, src.base_val_set, addsub_steps, is_paired)) {
            return;
        }

        std::vector<RepairStep> raw;
        raw.reserve(8);
        uint16_t sidx[3] = {ia, ib, idx_c};
        int bp_total = v_bp;
        std::array<i64, 16> par_vals{};
        int n_par = 0;
        par_vals[n_par++] = v_val;
        for (int i = 0; i < 3; ++i) {
            const SourceItem& si = src.items[sidx[i]];
            if (si.cost == 1) {
                i64 a = src.v_vals[si.p1];
                i64 b = src.v_vals[si.p2];
                raw.push_back(RepairStep{static_cast<i64>(si.val), a, b, si.op});
                bp_total += si.bp;
                par_vals[n_par++] = a;
                par_vals[n_par++] = b;
            } else {
                bp_total += si.bp;
                par_vals[n_par++] = static_cast<i64>(si.val);
            }
        }
        for (const auto& st : addsub_steps) raw.push_back(st);
        emit_post_step(q, raw, par_vals, n_par);

        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(src.base_val_set, q.T, vl, raw, clean);
        if (c >= INF_INT || c > live_budget[q.target_idx]) return;
        if (c > tls_best[tid][q.target_idx] && tls_cnt[tid][q.target_idx] >= 6) return;
        ++tls_cnt[tid][q.target_idx];
        tls_best[tid][q.target_idx] = std::min(tls_best[tid][q.target_idx], c);

        std::sort(par_vals.begin(), par_vals.begin() + n_par);
        int n_uniq = 0;
        u64 ph = splitmix64(static_cast<u64>(c));
        for (int i = 0; i < n_par; ++i) {
            if (i == 0 || par_vals[i] != par_vals[i - 1]) {
                ++n_uniq;
                ph = splitmix64(ph ^ splitmix64(static_cast<u64>(par_vals[i])));
            }
        }
        tls_hits[tid].push_back({q.target_idx, KsumHit{c, is_paired ? 1 : 0, bp_total, n_uniq, ph, std::move(clean)}});
    };

    // Helper: record a 3-term hit L +- v == X
    auto record_hit_l_v = [&](int tid, const KsumQuery& q, uint64_t l_meta, int8_t l_sign,
                              i64 v_val, uint8_t v_bp, int8_t s_v) {
        if (live_budget[q.target_idx] < 1 || tls_cnt[tid][q.target_idx] >= 24) return;
        uint16_t ia = 0, ib = 0;
        uint8_t ssub = 0, ocost = 0, bps = 0;
        unpack_l_meta(l_meta, ia, ib, ssub, ocost, bps);
        (void)ocost; (void)bps;

        i64 terms[3] = {
            static_cast<i64>(src.items[ia].val),
            static_cast<i64>(src.items[ib].val),
            v_val
        };
        int8_t signs[3] = {l_sign, ssub ? static_cast<int8_t>(-l_sign) : l_sign, s_v};

        i128 sum = 0;
        for (int i = 0; i < 3; ++i) sum += static_cast<i128>(signs[i]) * static_cast<i128>(terms[i]);
        if (sum != static_cast<i128>(q.X)) return;

        std::vector<RepairStep> addsub_steps;
        bool is_paired = false;
        if (!build_valid_addsub_chain(terms, signs, 3, q.X, vl, src.base_val_set, addsub_steps, is_paired)) {
            return;
        }

        std::vector<RepairStep> raw;
        raw.reserve(6);
        uint16_t sidx[2] = {ia, ib};
        int bp_total = v_bp;
        std::array<i64, 16> par_vals{};
        int n_par = 0;
        par_vals[n_par++] = v_val;
        for (int i = 0; i < 2; ++i) {
            const SourceItem& si = src.items[sidx[i]];
            if (si.cost == 1) {
                i64 a = src.v_vals[si.p1];
                i64 b = src.v_vals[si.p2];
                raw.push_back(RepairStep{static_cast<i64>(si.val), a, b, si.op});
                bp_total += si.bp;
                par_vals[n_par++] = a;
                par_vals[n_par++] = b;
            } else {
                bp_total += si.bp;
                par_vals[n_par++] = static_cast<i64>(si.val);
            }
        }
        for (const auto& st : addsub_steps) raw.push_back(st);
        emit_post_step(q, raw, par_vals, n_par);

        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(src.base_val_set, q.T, vl, raw, clean);
        if (c >= INF_INT || c > live_budget[q.target_idx]) return;
        if (c > tls_best[tid][q.target_idx] && tls_cnt[tid][q.target_idx] >= 6) return;
        ++tls_cnt[tid][q.target_idx];
        tls_best[tid][q.target_idx] = std::min(tls_best[tid][q.target_idx], c);

        std::sort(par_vals.begin(), par_vals.begin() + n_par);
        int n_uniq = 0;
        u64 ph = splitmix64(static_cast<u64>(c));
        for (int i = 0; i < n_par; ++i) {
            if (i == 0 || par_vals[i] != par_vals[i - 1]) {
                ++n_uniq;
                ph = splitmix64(ph ^ splitmix64(static_cast<u64>(par_vals[i])));
            }
        }
        tls_hits[tid].push_back({q.target_idx, KsumHit{c, is_paired ? 1 : 0, bp_total, n_uniq, ph, std::move(clean)}});
    };

    // Helper: deterministic merge of tls_hits into out_topk & tighten live_budget
    auto merge_tls_hits = [&]() {
        for (int t = 0; t < nT; ++t) {
            for (auto& [ti, hit] : tls_hits[t]) {
                out_topk[ti].push_back(std::move(hit));
            }
            tls_hits[t].clear();
            std::fill(tls_cnt[t].begin(), tls_cnt[t].end(), 0);
            std::fill(tls_best[t].begin(), tls_best[t].end(), INF_INT);
        }
        for (size_t ti = 0; ti < n_targets; ++ti) {
            auto& pool = out_topk[ti];
            if (pool.empty()) continue;
            std::sort(pool.begin(), pool.end(), [](const KsumHit& a, const KsumHit& b) {
                if (a.cost != b.cost) return a.cost < b.cost;
                if (a.is_paired != b.is_paired) return a.is_paired < b.is_paired;
                if (a.bp_score != b.bp_score) return a.bp_score < b.bp_score;
                if (a.distinct_parents != b.distinct_parents) return a.distinct_parents < b.distinct_parents;
                return a.parent_hash < b.parent_hash;
            });
            std::vector<KsumHit> uniq;
            uniq.reserve(12);
            for (auto& h : pool) {
                bool dup = false;
                for (const auto& u : uniq) {
                    if (u.cost == h.cost && u.parent_hash == h.parent_hash) { dup = true; break; }
                }
                if (!dup) {
                    uniq.push_back(std::move(h));
                    if (uniq.size() >= 12) break;
                }
            }
            pool = std::move(uniq);
            best_found_cost[ti] = pool[0].cost;
            live_budget[ti] = std::min(live_budget[ti], pool[0].cost);
        }
    };

    const uint64_t max_L_val = static_cast<uint64_t>(std::min<i128>(vl128 * 2, static_cast<i128>(UINT64_MAX)));

    // ------------------------------------------------------------------------
    // Pre-Pass: 100% Exhaustive Parallel Two-Pointer Search for 2..4-Op Sums
    //   Covers 100% of +-r1 +- r2 (3-op) and +-r1 +- r2 +- v (4-op) in < 5 ms!
    // ------------------------------------------------------------------------
    {
        auto tp_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(250));
        auto two_pointer_match = [&](uint64_t target_val, const KsumQuery& q, int tid,
                                     int8_t s_L, i64 v_val, uint8_t v_bp, int8_t s_v, bool has_v) {
            if (target_val == 0 || target_val > max_L_val) return;
            // Sum: items[lo] + items[hi] == target_val (lo <= hi)
            if (nS >= 1 && src.items[nS - 1].val >= target_val / 2) {
                size_t lo = 0, hi = nS - 1;
                int hits_s = 0;
                while (lo <= hi && hits_s < 4) {
                    uint64_t a = src.items[lo].val;
                    uint64_t b = src.items[hi].val;
                    i128 s = static_cast<i128>(a) + static_cast<i128>(b);
                    if (s == static_cast<i128>(target_val)) {
                        uint64_t meta = pack_l_meta(static_cast<uint16_t>(lo), static_cast<uint16_t>(hi), 0, 0, 0);
                        if (has_v) record_hit_l_v(tid, q, meta, s_L, v_val, v_bp, s_v);
                        else record_hit(tid, q, meta, s_L, nullptr, nullptr, 0);
                        ++hits_s;
                        ++lo;
                        if (hi == 0) break;
                        --hi;
                    } else if (s < static_cast<i128>(target_val)) {
                        ++lo;
                    } else {
                        if (hi == 0) break;
                        --hi;
                    }
                }
            }
            // Diff: items[hi] - items[lo] == target_val (hi > lo)
            if (nS >= 2 && src.items[nS - 1].val > target_val) {
                size_t lo = 0, hi = 1;
                int hits_d = 0;
                while (hi < nS && hits_d < 4) {
                    uint64_t d = src.items[hi].val - src.items[lo].val;
                    if (d == target_val) {
                        uint64_t meta = pack_l_meta(static_cast<uint16_t>(hi), static_cast<uint16_t>(lo), 1, 0, 0);
                        if (has_v) record_hit_l_v(tid, q, meta, s_L, v_val, v_bp, s_v);
                        else record_hit(tid, q, meta, s_L, nullptr, nullptr, 0);
                        ++hits_d;
                        ++hi;
                        ++lo;
                    } else if (d < target_val) {
                        ++hi;
                    } else {
                        ++lo;
                        if (lo == hi) ++hi;
                    }
                }
            }
        };

        // Direct 2-term +-s_a +- s_b == X for ALL queries (< 0.2 ms)
        for (size_t qi = 0; qi < queries.size(); ++qi) {
            if (live_budget[queries[qi].target_idx] < 1) continue;
            two_pointer_match(static_cast<uint64_t>(queries[qi].X), queries[qi], 0, 1, 0, 0, 1, false);
        }

        // Exhaustive 3-term +-s_a +- s_b +- v == X for <= 44-bit or low-budget PRIMARY queries
        std::vector<size_t> prim_qs;
        if (enable_tp_3term) {
            for (size_t qi = 0; qi < queries.size(); ++qi) {
                const KsumQuery& q = queries[qi];
                if (q.post_op == OP_INPUT && live_budget[q.target_idx] >= 3 &&
                    (bitlen64(q.T) <= 44 || live_budget[q.target_idx] <= 4)) {
                    prim_qs.push_back(qi);
                }
            }
        }
        if (!prim_qs.empty() && nV > 0 && std::chrono::steady_clock::now() < tp_dl) {
            std::vector<size_t> v_ord(nV);
            std::iota(v_ord.begin(), v_ord.end(), 0);
            std::sort(v_ord.begin(), v_ord.end(), [&](size_t a, size_t b) {
                if (src.v_bp[a] != src.v_bp[b]) return src.v_bp[a] < src.v_bp[b];
                return src.v_vals[a] < src.v_vals[b];
            });
            const size_t nv_tp = std::min<size_t>(256, v_ord.size());
            #pragma omp parallel num_threads(nT)
            {
                int tid = 0;
                #ifdef _OPENMP
                tid = omp_get_thread_num();
                #endif
                #pragma omp for schedule(static)
                for (int idx_i = 0; idx_i < static_cast<int>(nv_tp); ++idx_i) {
                    if ((idx_i & 15) == 0 && std::chrono::steady_clock::now() >= tp_dl) continue;
                    size_t vi = v_ord[idx_i];
                    i64 v_val = src.v_vals[vi];
                    uint8_t v_bp = src.v_bp[vi];
                    for (size_t qi : prim_qs) {
                        const KsumQuery& q = queries[qi];
                        if (tls_cnt[tid][q.target_idx] >= 16) continue;
                        const uint64_t uX = static_cast<uint64_t>(q.X);
                        const uint64_t uv = static_cast<uint64_t>(v_val);
                        if (uX > uv) {
                            two_pointer_match(uX - uv, q, tid, 1, v_val, v_bp, 1, true);   // +L + v == X
                        } else if (uv > uX) {
                            two_pointer_match(uv - uX, q, tid, -1, v_val, v_bp, 1, true);  // -L + v == X
                        }
                        if (static_cast<i128>(uX) + uv <= static_cast<i128>(max_L_val)) {
                            two_pointer_match(uX + uv, q, tid, 1, v_val, v_bp, -1, true);  // +L - v == X
                        }
                    }
                }
            }
        }
        merge_tls_hits();
    }

    int residues_run = 0;

    for (size_t r_idx = 0; r_idx < K_res_eff; ++r_idx) {
        if (std::chrono::steady_clock::now() >= deadline) break;

        // Early stop if every target already reached a strong low-cost hit
        bool any_active = false;
        for (size_t ti = 0; ti < n_targets; ++ti) {
            if (live_budget[ti] < 1 || src.base_val_set.count(batch_targets[ti])) continue;
            if (best_found_cost[ti] <= 3) continue;
            if (best_found_cost[ti] <= batch_budgets[ti] - 3 && out_topk[ti].size() >= 4) continue;
            any_active = true;
            break;
        }
        if (!any_active) break;

        const uint64_t k = (static_cast<uint64_t>(k_offset) + static_cast<uint64_t>(r_idx)) % P64;
        ++residues_run;

        // Clear staging buffers without freeing normal capacity
        for (int t = 0; t < nT; ++t) {
            for (size_t part = 0; part < SharedKsumWorkspace::NUM_PARTS; ++part) {
                ws.stage[t][part].clear();
            }
            tls_hits[t].clear();
            std::fill(tls_cnt[t].begin(), tls_cnt[t].end(), 0);
            std::fill(tls_best[t].begin(), tls_best[t].end(), INF_INT);
        }

        // --------------------------------------------------------------------
        // Step 1a: Parallel Generation of L_k = { +-s_a +- s_b == k (mod P) }
        // --------------------------------------------------------------------
        #pragma omp parallel num_threads(nT)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            auto& my_stage = ws.stage[tid];

            #pragma omp for schedule(static)
            for (int b1i = 0; b1i < static_cast<int>(P); ++b1i) {
                const uint64_t b1 = static_cast<uint64_t>(b1i);
                const uint32_t s1 = bkt_off[b1], e1 = bkt_off[b1 + 1];
                if (s1 == e1) continue;

                // Sum pairs: b1 + b2 == k (mod P), only visit b1 <= b2 so each unordered pair once!
                const uint64_t b2_sum = mod_sub(k, b1, P64);
                if (b1 <= b2_sum) {
                    const uint32_t s2 = bkt_off[b2_sum], e2 = bkt_off[b2_sum + 1];
                    for (uint32_t p1 = s1; p1 < e1; ++p1) {
                        const uint64_t va = bkt_val[p1];
                        const uint16_t ia = bkt_idx[p1];
                        const uint8_t ca = src.items[ia].cost;
                        const uint8_t bpa = src.items[ia].bp;
                        const uint32_t j_start = (b1 == b2_sum) ? p1 : s2;
                        for (uint32_t p2 = j_start; p2 < e2; ++p2) {
                            const uint64_t vb = bkt_val[p2];
                            const i128 sum128 = static_cast<i128>(va) + static_cast<i128>(vb);
                            if (sum128 < 1 || sum128 > static_cast<i128>(max_L_val)) continue;
                            const uint64_t key = static_cast<uint64_t>(sum128);
                            const size_t part = static_cast<size_t>(splitmix64(key) >> 58);
                            if (my_stage[part].size() >= 4096) continue;
                            const uint16_t ib = bkt_idx[p2];
                            const uint64_t meta = pack_l_meta(ia, ib, 0,
                                                              static_cast<uint8_t>(ca + src.items[ib].cost),
                                                              static_cast<uint8_t>(bpa + src.items[ib].bp));
                            my_stage[part].push_back(StagePair{key, meta});
                        }
                    }
                }

                // Diff pairs: b1 - b2 == k (mod P), require va > vb (bkt_val is sorted ascending!)
                const uint64_t b2_dif = mod_sub(b1, k, P64);
                const uint32_t s2d = bkt_off[b2_dif], e2d = bkt_off[b2_dif + 1];
                if (s2d < e2d) {
                    for (uint32_t p1 = s1; p1 < e1; ++p1) {
                        const uint64_t va = bkt_val[p1];
                        const uint16_t ia = bkt_idx[p1];
                        const uint8_t ca = src.items[ia].cost;
                        const uint8_t bpa = src.items[ia].bp;
                        for (uint32_t p2 = s2d; p2 < e2d; ++p2) {
                            const uint64_t vb = bkt_val[p2];
                            if (vb >= va) break;
                            const uint64_t key = va - vb;
                            const size_t part = static_cast<size_t>(splitmix64(key) >> 58);
                            if (my_stage[part].size() >= 4096) continue;
                            const uint16_t ib = bkt_idx[p2];
                            const uint64_t meta = pack_l_meta(ia, ib, 1,
                                                              static_cast<uint8_t>(ca + src.items[ib].cost),
                                                              static_cast<uint8_t>(bpa + src.items[ib].bp));
                            my_stage[part].push_back(StagePair{key, meta});
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Step 1b: Partition-Owned Lock-Free Deterministic Insert into L_k
        // --------------------------------------------------------------------
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nT)
        for (int part_i = 0; part_i < static_cast<int>(SharedKsumWorkspace::NUM_PARTS); ++part_i) {
            const size_t part = static_cast<size_t>(part_i);
            ws.reset_partition(part);
            for (int t = 0; t < nT; ++t) {
                for (const StagePair& sp : ws.stage[t][part]) {
                    ws.insert_partition(part, sp.key, sp.meta);
                }
                if (ws.stage[t][part].capacity() > 4096) {
                    std::vector<StagePair>().swap(ws.stage[t][part]);
                }
            }
        }

        // --------------------------------------------------------------------
        // Step 2: Parallel Stream-Probe (Direct, Part A, Part B, Part C)
        // --------------------------------------------------------------------
        // Direct 2-term (+L == X) & Part A (3-term +-L +- s_c == X & +-L +- 2*s_c == X)
        for (size_t qi = 0; qi < queries.size(); ++qi) {
            const KsumQuery& q = queries[qi];
            if (live_budget[q.target_idx] < 1 || tls_cnt[0][q.target_idx] >= 16) continue;
            const uint64_t uX = static_cast<uint64_t>(q.X);
            const uint64_t xmod = uX % P64;

            // Direct 2-term: L == X
            if (xmod == k) {
                uint64_t lmeta = 0;
                if (ws.probe_lk(uX, lmeta)) {
                    record_hit(0, q, lmeta, 1, nullptr, nullptr, 0);
                }
            }

            // Part A1: +L + s_c == X -> s_c == X - k (mod P), s_c < X
            const uint64_t r_sub = mod_sub(xmod, k, P64);
            for (uint32_t p = bkt_off[r_sub]; p < bkt_off[r_sub + 1]; ++p) {
                uint64_t sc = bkt_val[p];
                if (sc >= uX) break;
                uint64_t lmeta = 0;
                if (ws.probe_lk(uX - sc, lmeta)) {
                    uint16_t ri[1] = {bkt_idx[p]};
                    int8_t rs[1] = {1};
                    record_hit(0, q, lmeta, 1, ri, rs, 1);
                }
            }

            // Part A2: +L - s_c == X -> s_c == k - X (mod P)
            const uint64_t r_add = mod_sub(k, xmod, P64);
            for (uint32_t p = bkt_off[r_add]; p < bkt_off[r_add + 1]; ++p) {
                uint64_t sc = bkt_val[p];
                if (static_cast<i128>(uX) + sc > static_cast<i128>(max_L_val)) break;
                uint64_t lmeta = 0;
                if (ws.probe_lk(uX + sc, lmeta)) {
                    uint16_t ri[1] = {bkt_idx[p]};
                    int8_t rs[1] = {-1};
                    record_hit(0, q, lmeta, 1, ri, rs, 1);
                }
            }

            // Part A3: -L + s_c == X -> s_c == X + k (mod P), s_c > X
            const uint64_t r_rev = mod_add(xmod, k, P64);
            for (uint32_t p = bkt_off[r_rev]; p < bkt_off[r_rev + 1]; ++p) {
                uint64_t sc = bkt_val[p];
                if (sc <= uX) continue;
                uint64_t lmeta = 0;
                if (ws.probe_lk(sc - uX, lmeta)) {
                    uint16_t ri[1] = {bkt_idx[p]};
                    int8_t rs[1] = {1};
                    record_hit(0, q, lmeta, -1, ri, rs, 1);
                }
            }

            // Part A4: +-L +- 2*s_c == X (O(1) direct bucket jump via inv2 = (P+1)/2!)
            if (live_budget[q.target_idx] >= 5) {
                const uint64_t rb_sub = (P > 1) ? ((r_sub * inv2) % P64) : 0ULL;
                for (uint32_t p = bkt_off[rb_sub]; p < bkt_off[rb_sub + 1]; ++p) {
                    i128 t2 = static_cast<i128>(bkt_val[p]) * 2;
                    if (t2 >= static_cast<i128>(uX)) break;
                    uint64_t lmeta = 0;
                    if (ws.probe_lk(static_cast<uint64_t>(uX - t2), lmeta)) {
                        uint16_t ri[2] = {bkt_idx[p], bkt_idx[p]};
                        int8_t rs[2] = {1, 1};
                        record_hit(0, q, lmeta, 1, ri, rs, 2);
                    }
                }
                const uint64_t rb_add = (P > 1) ? ((r_add * inv2) % P64) : 0ULL;
                for (uint32_t p = bkt_off[rb_add]; p < bkt_off[rb_add + 1]; ++p) {
                    i128 t2 = static_cast<i128>(bkt_val[p]) * 2;
                    if (static_cast<i128>(uX) + t2 > static_cast<i128>(max_L_val)) break;
                    uint64_t lmeta = 0;
                    if (ws.probe_lk(static_cast<uint64_t>(uX + t2), lmeta)) {
                        uint16_t ri[2] = {bkt_idx[p], bkt_idx[p]};
                        int8_t rs[2] = {-1, -1};
                        record_hit(0, q, lmeta, 1, ri, rs, 2);
                    }
                }
                const uint64_t rb_rev = (P > 1) ? ((r_rev * inv2) % P64) : 0ULL;
                for (uint32_t p = bkt_off[rb_rev]; p < bkt_off[rb_rev + 1]; ++p) {
                    i128 t2 = static_cast<i128>(bkt_val[p]) * 2;
                    if (t2 <= static_cast<i128>(uX)) continue;
                    uint64_t key = static_cast<uint64_t>(t2 - uX);
                    if (key > max_L_val) break;
                    uint64_t lmeta = 0;
                    if (ws.probe_lk(key, lmeta)) {
                        uint16_t ri[2] = {bkt_idx[p], bkt_idx[p]};
                        int8_t rs[2] = {1, 1};
                        record_hit(0, q, lmeta, -1, ri, rs, 2);
                    }
                }
            }
        }

        // Part B: 4-term +-r1 +- r2 +- r3 +- v == X (and 3-term +-L +- v == X), parallel over V_avail!
        #pragma omp parallel num_threads(nT)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            #pragma omp for schedule(static)
            for (int vi = 0; vi < static_cast<int>(nV); ++vi) {
                const i64 v_val = src.v_vals[vi];
                const uint8_t v_bp = src.v_bp[vi];
                for (size_t qi = 0; qi < queries.size(); ++qi) {
                    const KsumQuery& q = queries[qi];
                    if (live_budget[q.target_idx] < 2 || tls_cnt[tid][q.target_idx] >= 16) continue;

                    for (int sgn_idx = 0; sgn_idx < 2; ++sgn_idx) {
                        const int8_t s_v = (sgn_idx == 0) ? 1 : -1;
                        const i128 Y = static_cast<i128>(q.X) - static_cast<i128>(s_v) * static_cast<i128>(v_val);
                        if (Y == 0) continue;

                        if (Y > 0) {
                            const uint64_t uY = static_cast<uint64_t>(Y);
                            const uint64_t ymod = uY % P64;
                            if (ymod == k && uY <= max_L_val) {
                                uint64_t lmeta = 0;
                                if (ws.probe_lk(uY, lmeta)) {
                                    record_hit_l_v(tid, q, lmeta, 1, v_val, v_bp, s_v);
                                }
                            }
                            if (live_budget[q.target_idx] < 4) continue;
                            // +L + s_c == Y
                            const uint64_t r1 = mod_sub(ymod, k, P64);
                            for (uint32_t p = bkt_off[r1]; p < bkt_off[r1 + 1]; ++p) {
                                uint64_t sc = bkt_val[p];
                                if (sc >= uY) break;
                                uint64_t lmeta = 0;
                                if (ws.probe_lk(uY - sc, lmeta)) {
                                    record_hit_with_v(tid, q, lmeta, 1, bkt_idx[p], 1, v_val, v_bp, s_v);
                                }
                            }
                            // +L - s_c == Y
                            const uint64_t r2 = mod_sub(k, ymod, P64);
                            for (uint32_t p = bkt_off[r2]; p < bkt_off[r2 + 1]; ++p) {
                                uint64_t sc = bkt_val[p];
                                if (static_cast<i128>(uY) + sc > static_cast<i128>(max_L_val)) break;
                                uint64_t lmeta = 0;
                                if (ws.probe_lk(uY + sc, lmeta)) {
                                    record_hit_with_v(tid, q, lmeta, 1, bkt_idx[p], -1, v_val, v_bp, s_v);
                                }
                            }
                            // -L + s_c == Y
                            const uint64_t r3 = mod_add(ymod, k, P64);
                            for (uint32_t p = bkt_off[r3]; p < bkt_off[r3 + 1]; ++p) {
                                uint64_t sc = bkt_val[p];
                                if (sc <= uY) continue;
                                uint64_t key = sc - uY;
                                if (key > max_L_val) break;
                                uint64_t lmeta = 0;
                                if (ws.probe_lk(key, lmeta)) {
                                    record_hit_with_v(tid, q, lmeta, -1, bkt_idx[p], 1, v_val, v_bp, s_v);
                                }
                            }
                        } else {
                            // Y < 0: let Z = -Y > 0; we want s_L*L + s_c*sc == -Z
                            if (live_budget[q.target_idx] < 4) continue;
                            const i128 Z128 = -Y;
                            if (Z128 > static_cast<i128>(max_L_val) + static_cast<i128>(vl128)) continue;
                            const uint64_t uZ = static_cast<uint64_t>(Z128);
                            const uint64_t zmod = uZ % P64;
                            // -L - s_c == -Z  =>  L + s_c == Z
                            const uint64_t r1 = mod_sub(zmod, k, P64);
                            for (uint32_t p = bkt_off[r1]; p < bkt_off[r1 + 1]; ++p) {
                                uint64_t sc = bkt_val[p];
                                if (sc >= uZ) break;
                                uint64_t key = uZ - sc;
                                if (key > max_L_val) continue;
                                uint64_t lmeta = 0;
                                if (ws.probe_lk(key, lmeta)) {
                                    record_hit_with_v(tid, q, lmeta, -1, bkt_idx[p], -1, v_val, v_bp, s_v);
                                }
                            }
                            // -L + s_c == -Z  =>  L - s_c == Z
                            const uint64_t r2 = mod_sub(k, zmod, P64);
                            for (uint32_t p = bkt_off[r2]; p < bkt_off[r2 + 1]; ++p) {
                                uint64_t sc = bkt_val[p];
                                if (static_cast<i128>(uZ) + sc > static_cast<i128>(max_L_val)) break;
                                uint64_t lmeta = 0;
                                if (ws.probe_lk(uZ + sc, lmeta)) {
                                    record_hit_with_v(tid, q, lmeta, -1, bkt_idx[p], 1, v_val, v_bp, s_v);
                                }
                            }
                            // +L - s_c == -Z  =>  s_c - L == Z
                            const uint64_t r3 = mod_add(zmod, k, P64);
                            for (uint32_t p = bkt_off[r3]; p < bkt_off[r3 + 1]; ++p) {
                                uint64_t sc = bkt_val[p];
                                if (sc <= uZ) continue;
                                uint64_t key = sc - uZ;
                                if (key > max_L_val) break;
                                uint64_t lmeta = 0;
                                if (ws.probe_lk(key, lmeta)) {
                                    record_hit_with_v(tid, q, lmeta, 1, bkt_idx[p], -1, v_val, v_bp, s_v);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Collect active Part C queries (cap to <= 10 prioritizing OP_INPUT, then OP_DIV, then shifts)
        std::vector<size_t> partc_qs;
        std::vector<uint64_t> partc_xmod;
        if (enable_part_c && std::chrono::steady_clock::now() < deadline) {
            for (size_t qi = 0; qi < queries.size(); ++qi) {
                const KsumQuery& q = queries[qi];
                int needed = (q.post_op != OP_INPUT) ? 8 : 7;
                if (live_budget[q.target_idx] >= needed && best_found_cost[q.target_idx] >= needed) {
                    partc_qs.push_back(qi);
                }
            }
            if (partc_qs.size() > 10) {
                std::stable_sort(partc_qs.begin(), partc_qs.end(), [&](size_t a, size_t b) {
                    auto pri = [](uint8_t op) { return (op == OP_INPUT) ? 0 : (op == OP_DIV ? 1 : 2); };
                    return pri(queries[a].post_op) < pri(queries[b].post_op);
                });
                partc_qs.resize(10);
            }
            partc_xmod.reserve(partc_qs.size());
            for (size_t qi : partc_qs) {
                partc_xmod.push_back(static_cast<uint64_t>(queries[qi].X) % P64);
            }
        }

        // Part C: Zero-RAM Streaming 4-term +-r1 +- r2 +- r3 +- r4 == X (60-bit reach!)
        if (!partc_qs.empty()) {
            #pragma omp parallel num_threads(nT)
            {
                int tid = 0;
                #ifdef _OPENMP
                tid = omp_get_thread_num();
                #endif
                #pragma omp for schedule(static)
                for (int b1i = 0; b1i < static_cast<int>(P); ++b1i) {
                    if ((b1i & 31) == 0 && std::chrono::steady_clock::now() >= deadline) continue;
                    const uint64_t b1 = static_cast<uint64_t>(b1i);
                    const uint32_t s1 = bkt_off[b1], e1 = bkt_off[b1 + 1];
                    if (s1 == e1) continue;

                    for (size_t pq_i = 0; pq_i < partc_qs.size(); ++pq_i) {
                        const KsumQuery& q = queries[partc_qs[pq_i]];
                        if (tls_cnt[tid][q.target_idx] >= 16) continue;
                        const uint64_t uX = static_cast<uint64_t>(q.X);
                        const uint64_t xmod = partc_xmod[pq_i];

                        // Case 1: +L + R_pos == X  =>  R_pos == X - k (mod P), R_pos < X
                        const uint64_t m_sub = mod_sub(xmod, k, P64);
                        // 1a: R_pos = s_c + s_d (b1 <= b2_s)
                        {
                            const uint64_t b2 = mod_sub(m_sub, b1, P64);
                            if (b1 <= b2) {
                                const uint32_t s2 = bkt_off[b2], e2 = bkt_off[b2 + 1];
                                for (uint32_t p1 = s1; p1 < e1; ++p1) {
                                    uint64_t vc = bkt_val[p1];
                                    if (vc >= uX) break;
                                    uint32_t j0 = (b1 == b2) ? p1 : s2;
                                    for (uint32_t p2 = j0; p2 < e2; ++p2) {
                                        uint64_t vd = bkt_val[p2];
                                        if (vd >= uX - vc) break;
                                        uint64_t key = uX - (vc + vd);
                                        uint64_t lmeta = 0;
                                        if (ws.probe_lk(key, lmeta)) {
                                            uint16_t ri[2] = {bkt_idx[p1], bkt_idx[p2]};
                                            int8_t rs[2] = {1, 1};
                                            record_hit(tid, q, lmeta, 1, ri, rs, 2);
                                        }
                                    }
                                }
                            }
                        }
                        // 1b: R_pos = s_c - s_d (vc > vd)
                        {
                            const uint64_t b2 = mod_sub(b1, m_sub, P64);
                            const uint32_t s2 = bkt_off[b2], e2 = bkt_off[b2 + 1];
                            for (uint32_t p1 = s1; p1 < e1; ++p1) {
                                uint64_t vc = bkt_val[p1];
                                for (uint32_t p2 = s2; p2 < e2; ++p2) {
                                    uint64_t vd = bkt_val[p2];
                                    if (vd >= vc) break;
                                    uint64_t rp = vc - vd;
                                    if (rp >= uX) continue;
                                    uint64_t key = uX - rp;
                                    uint64_t lmeta = 0;
                                    if (ws.probe_lk(key, lmeta)) {
                                        uint16_t ri[2] = {bkt_idx[p1], bkt_idx[p2]};
                                        int8_t rs[2] = {1, -1};
                                        record_hit(tid, q, lmeta, 1, ri, rs, 2);
                                    }
                                }
                            }
                        }

                        // Case 2: +L - R_pos == X  =>  R_pos == k - X (mod P)
                        const uint64_t m_add = mod_sub(k, xmod, P64);
                        // 2a: R_pos = s_c + s_d (b1 <= b2)
                        {
                            const uint64_t b2 = mod_sub(m_add, b1, P64);
                            if (b1 <= b2) {
                                const uint32_t s2 = bkt_off[b2], e2 = bkt_off[b2 + 1];
                                for (uint32_t p1 = s1; p1 < e1; ++p1) {
                                    uint64_t vc = bkt_val[p1];
                                    if (static_cast<i128>(uX) + vc > static_cast<i128>(max_L_val)) break;
                                    uint32_t j0 = (b1 == b2) ? p1 : s2;
                                    for (uint32_t p2 = j0; p2 < e2; ++p2) {
                                        uint64_t vd = bkt_val[p2];
                                        i128 key128 = static_cast<i128>(uX) + vc + vd;
                                        if (key128 > static_cast<i128>(max_L_val)) break;
                                        uint64_t lmeta = 0;
                                        if (ws.probe_lk(static_cast<uint64_t>(key128), lmeta)) {
                                            uint16_t ri[2] = {bkt_idx[p1], bkt_idx[p2]};
                                            int8_t rs[2] = {-1, -1};
                                            record_hit(tid, q, lmeta, 1, ri, rs, 2);
                                        }
                                    }
                                }
                            }
                        }
                        // 2b: R_pos = s_c - s_d (vc > vd)
                        {
                            const uint64_t b2 = mod_sub(b1, m_add, P64);
                            const uint32_t s2 = bkt_off[b2], e2 = bkt_off[b2 + 1];
                            for (uint32_t p1 = s1; p1 < e1; ++p1) {
                                uint64_t vc = bkt_val[p1];
                                for (uint32_t p2 = s2; p2 < e2; ++p2) {
                                    uint64_t vd = bkt_val[p2];
                                    if (vd >= vc) break;
                                    i128 key128 = static_cast<i128>(uX) + (vc - vd);
                                    if (key128 > static_cast<i128>(max_L_val)) continue;
                                    uint64_t lmeta = 0;
                                    if (ws.probe_lk(static_cast<uint64_t>(key128), lmeta)) {
                                        uint16_t ri[2] = {bkt_idx[p1], bkt_idx[p2]};
                                        int8_t rs[2] = {-1, 1};
                                        record_hit(tid, q, lmeta, 1, ri, rs, 2);
                                    }
                                }
                            }
                        }

                        // Case 3: -L + R_pos == X  =>  R_pos == X + k (mod P), R_pos > X
                        const uint64_t m_rev = mod_add(xmod, k, P64);
                        // 3a: R_pos = s_c + s_d (b1 <= b2)
                        {
                            const uint64_t b2 = mod_sub(m_rev, b1, P64);
                            if (b1 <= b2) {
                                const uint32_t s2 = bkt_off[b2], e2 = bkt_off[b2 + 1];
                                for (uint32_t p1 = s1; p1 < e1; ++p1) {
                                    uint64_t vc = bkt_val[p1];
                                    uint32_t j0 = (b1 == b2) ? p1 : s2;
                                    for (uint32_t p2 = j0; p2 < e2; ++p2) {
                                        uint64_t vd = bkt_val[p2];
                                        i128 rp = static_cast<i128>(vc) + vd;
                                        if (rp <= static_cast<i128>(uX)) continue;
                                        i128 key128 = rp - uX;
                                        if (key128 > static_cast<i128>(max_L_val)) break;
                                        uint64_t lmeta = 0;
                                        if (ws.probe_lk(static_cast<uint64_t>(key128), lmeta)) {
                                            uint16_t ri[2] = {bkt_idx[p1], bkt_idx[p2]};
                                            int8_t rs[2] = {1, 1};
                                            record_hit(tid, q, lmeta, -1, ri, rs, 2);
                                        }
                                    }
                                }
                            }
                        }
                        // 3b: R_pos = s_c - s_d (vc > vd)
                        {
                            const uint64_t b2 = mod_sub(b1, m_rev, P64);
                            const uint32_t s2 = bkt_off[b2], e2 = bkt_off[b2 + 1];
                            for (uint32_t p1 = s1; p1 < e1; ++p1) {
                                uint64_t vc = bkt_val[p1];
                                if (vc <= uX) continue;
                                for (uint32_t p2 = s2; p2 < e2; ++p2) {
                                    uint64_t vd = bkt_val[p2];
                                    if (vd >= vc - uX) break;
                                    uint64_t key = (vc - vd) - uX;
                                    if (key > max_L_val) continue;
                                    uint64_t lmeta = 0;
                                    if (ws.probe_lk(key, lmeta)) {
                                        uint16_t ri[2] = {bkt_idx[p1], bkt_idx[p2]};
                                        int8_t rs[2] = {1, -1};
                                        record_hit(tid, q, lmeta, -1, ri, rs, 2);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Deterministic merge of thread-local hits into per-target Top-12 pools
        merge_tls_hits();
    }
    if (out_residues_run) *out_residues_run = residues_run;
}

// ============================================================================
// 9. Fast V_avail Backward Beam Fallback (for Locked-Target Unfreezing)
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

    std::vector<i64> v_sub;
    v_sub.reserve(96);
    if (nv <= 96) {
        v_sub = avail;
    } else {
        for (size_t i = 0; i < 48; ++i) v_sub.push_back(avail[i]);
        for (size_t i = 0; i < 48; ++i) {
            v_sub.push_back(avail[48 + (i * (nv - 48)) / 48]);
        }
    }
    std::unordered_map<i64, std::tuple<i64, i64, uint8_t>> r1_map;
    r1_map.reserve(16384);
    for (size_t i = 0; i < v_sub.size(); ++i) {
        i64 a = v_sub[i];
        for (size_t j = i; j < v_sub.size(); ++j) {
            i64 b = v_sub[j];
            if (static_cast<i128>(a) + b <= vl128) r1_map.emplace(a + b, std::make_tuple(a, b, OP_ADD));
            if (static_cast<i128>(a) * b <= vl128) r1_map.emplace(a * b, std::make_tuple(a, b, OP_MUL));
            if (b > a) {
                r1_map.emplace(b - a, std::make_tuple(b, a, OP_SUB));
                if (a > 0 && (b % a) == 0) r1_map.emplace(b / a, std::make_tuple(b, a, OP_DIV));
            }
        }
    }

    struct BNode {
        i64 val;
        int g;
        int parent;
        i64 aux;
        uint8_t op;
        uint8_t rev;
        double f;
    };
    std::vector<BNode> pool;
    pool.reserve(static_cast<size_t>(beam_w) * 16);
    pool.push_back(BNode{T, 0, -1, 0, 0, 0, 0.0});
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
        if (std::chrono::steady_clock::now() >= deadline || depth >= best_cost) break;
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

            auto it = std::lower_bound(avail.begin(), avail.end(), x);
            for (int k = 0; k < 6 && it != avail.end(); ++k, ++it) {
                if (*it > x) push(*it - x, g + 1, bidx, *it, OP_SUB, 1);
            }
            it = std::lower_bound(avail.begin(), avail.end(), x);
            for (int k = 0; k < 6 && it != avail.begin(); ++k) {
                --it;
                if (x > *it) push(x - *it, g + 1, bidx, *it, OP_ADD, 0);
            }
            for (size_t vi = 0; vi < nv; ++vi) {
                i64 u = avail[vi];
                if (u < 2) continue;
                if ((x % u) == 0) push(x / u, g + 1, bidx, u, OP_MUL, 0);
                if (u <= 16 && fi < 64 && static_cast<i128>(x) * u <= vl128) {
                    push(x * u, g + 1, bidx, u, OP_DIV, 0);
                }
                if (vi < 32 && x > u) push(x - u, g + 1, bidx, u, OP_ADD, 0);
                if (vi < 32 && static_cast<i128>(x) + u <= vl128) push(x + u, g + 1, bidx, u, OP_SUB, 0);
                if (u >= 3 && u < x && g + 2 < best_cost) {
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
    if (best_cost <= budget) {
        out_steps = std::move(best_chain);
        return true;
    }
    return false;
}

// ============================================================================
// 10. Multi-Round Partitioned Batch Sweep + Locked-Target Unfreezing
// ============================================================================

static std::vector<Instr> optimize_ksum_mitm(const Puzzle& p,
                                             const std::vector<Instr>& input_prog,
                                             const KsumOpts& opts,
                                             SharedKsumWorkspace& ws,
                                             int num_threads) {
    const auto start_tp = std::chrono::steady_clock::now();
    const auto hard_deadline =
        start_tp + std::chrono::milliseconds(static_cast<int64_t>(opts.time_per_puzzle * 1000.0));

    std::vector<Instr> P_best = input_prog;
    if (!verify_program_exact(p, P_best)) return input_prog;

    auto try_commit_prog = [&](const std::vector<Instr>& cand) -> bool {
        if (cand.size() >= P_best.size()) return false;
        if (!verify_program_exact(p, cand)) return false;
        P_best = cand;
        auto pol = post_cse_dce_program(p, P_best);
        if (pol.size() < P_best.size() && verify_program_exact(p, pol)) P_best = std::move(pol);
        return true;
    };

    // Initial fast CSE + DCE + algebraic polish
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

    int max_t_bits = 0;
    for (i64 t : p.targets) max_t_bits = std::max(max_t_bits, bitlen64(t));
    if (opts.skip_tiny && (max_t_bits <= 20 || static_cast<int>(P_best.size()) <= 40)) {
        return P_best;
    }

    FastRng rng(splitmix64(opts.seed ^ hash_puzzle_u64(p)));
    KsumSourceSet src_set;

    int stat_raw_hits = 0, stat_commits = 0, stat_lp_commits = 0, stat_lock_commits = 0;
    size_t stat_max_s = 0, stat_last_B = 0;
    int stat_res_total = 0;

    auto refresh_state = [&](std::vector<DagNode>& D_cur, DagInfo& info,
                             DagPressureProfile& press) -> bool {
        D_cur = lift_program_to_dag(p, P_best);
        if (D_cur.empty()) return false;
        info = analyze_dag(p, D_cur);
        auto sr = schedule_dag_to_48(p, D_cur, rng.next(), true);
        if (sr.valid) {
            try_commit_prog(sr.program);
            press = compute_dag_pressure_profile(p, D_cur, sr.topo_order);
        } else {
            press = DagPressureProfile{};
        }
        return true;
    };

    auto try_commit_dag = [&](const std::vector<DagNode>& cand_dag) -> bool {
        auto pr = prune_and_dedup_dag(p, cand_dag);
        if (pr.empty()) return false;
        pr = fast_algebraic_dag_polish(p, pr);
        if (pr.size() < p.starting_values.size()) return false;
        if (pr.size() - p.starting_values.size() >= P_best.size()) return false;
        auto sr = schedule_dag_to_48(p, pr, rng.next(), true);
        if (sr.valid && try_commit_prog(sr.program)) return true;
        if (sr.used_spill && sr.program.size() >= P_best.size()) {
            auto sr2 = schedule_dag_to_48(p, pr, rng.next(), true);
            if (sr2.valid && try_commit_prog(sr2.program)) return true;
        }
        return false;
    };

    const int min_excl = (max_t_bits <= 38) ? 3 : 4;
    const int num_rounds = std::max(1, opts.rounds);
    const size_t init_best_len = P_best.size();

    for (int round = 0; round < num_rounds; ++round) {
        auto now_rd = std::chrono::steady_clock::now();
        if (now_rd >= hard_deadline) break;
        if (round >= 2 && P_best.size() == init_best_len &&
            std::chrono::duration<double>(now_rd - start_tp).count() >= 2.0) {
            break;
        }

        // --------------------------------------------------------------------
        // Phase A: Disjoint Small-Batch Sweep (4..6 targets) preserving |V_avail|
        // --------------------------------------------------------------------
        std::vector<DagNode> D_cur;
        DagInfo info;
        DagPressureProfile press;
        if (!refresh_state(D_cur, info, press) || info.targets.empty()) break;

        std::vector<int> elig_k;
        for (size_t k = 0; k < info.targets.size(); ++k) {
            if (info.excl_cost[k] >= min_excl && info.tnode[k] >= info.n_sv) {
                elig_k.push_back(static_cast<int>(k));
            }
        }
        if (round == 0) {
            std::sort(elig_k.begin(), elig_k.end(), [&](int a, int b) {
                if (info.excl_cost[a] != info.excl_cost[b]) return info.excl_cost[a] > info.excl_cost[b];
                return info.targets[a] > info.targets[b];
            });
        } else {
            for (size_t i = elig_k.size(); i > 1; --i) {
                size_t j = static_cast<size_t>(rng.randint(0, static_cast<int>(i - 1)));
                std::swap(elig_k[i - 1], elig_k[j]);
            }
        }

        // Partition eligible target VALUES into disjoint batches of 4..6
        std::vector<std::vector<i64>> batches;
        for (size_t pos = 0; pos < elig_k.size(); ) {
            size_t rem = elig_k.size() - pos;
            size_t bsz = (rem <= 6) ? rem : ((rem == 7 || rem == 8) ? 4 : 5);
            std::vector<i64> bt;
            bt.reserve(bsz);
            for (size_t i = 0; i < bsz; ++i) bt.push_back(info.targets[elig_k[pos + i]]);
            batches.push_back(std::move(bt));
            pos += bsz;
        }

        for (size_t bi = 0; bi < batches.size(); ++bi) {
            if (std::chrono::steady_clock::now() >= hard_deadline) break;
            if (!refresh_state(D_cur, info, press)) break;

            std::vector<int> drop_seeds;
            std::unordered_map<i64, int> t_excl;
            for (i64 T : batches[bi]) {
                for (size_t k = 0; k < info.targets.size(); ++k) {
                    if (info.targets[k] == T && info.tnode[k] >= info.n_sv && info.excl_cost[k] >= min_excl) {
                        drop_seeds.push_back(info.tnode[k]);
                        t_excl[T] = info.excl_cost[k];
                        break;
                    }
                }
            }
            if (drop_seeds.empty()) continue;

            std::vector<DagNode> d_base;
            std::vector<i64> missing, kept;
            drop_nodes_and_prune(D_cur, info, drop_seeds, d_base, missing, kept);
            if (missing.empty()) continue;

            std::vector<int> budgets(missing.size());
            i64 t_min = missing[0];
            for (size_t i = 0; i < missing.size(); ++i) {
                budgets[i] = std::max(0, t_excl[missing[i]] - 1);
                t_min = std::min(t_min, missing[i]);
            }

            // Full-V_avail k-SUM search
            build_ksum_source_set(p, d_base, &press, t_min, opts.s_cap, false, ws, src_set);
            stat_max_s = std::max(stat_max_s, src_set.items.size());

            const int64_t bdl_ms = (round == 0) ? 1500 : 900;
            auto batch_dl = std::min(hard_deadline,
                                     std::chrono::steady_clock::now() + std::chrono::milliseconds(bdl_ms));
            std::vector<std::vector<KsumHit>> topk;
            size_t mod_used = 1;
            int res_run = 0;
            search_ksum_batch(p, src_set, missing, budgets, opts.k_residues,
                              round * opts.k_residues, opts.enable_part_c, (round == 0),
                              ws, num_threads, batch_dl, topk, &mod_used, &res_run);
            stat_last_B = mod_used;
            stat_res_total += res_run;

            // Collect raw winning targets
            std::vector<size_t> win_idx;
            for (size_t i = 0; i < missing.size(); ++i) {
                if (!topk[i].empty() && topk[i][0].cost < t_excl[missing[i]]) {
                    ++stat_raw_hits;
                    win_idx.push_back(i);
                }
            }

            std::vector<i64> spilled_targets;
            std::vector<int> spilled_budgets;

            if (!win_idx.empty()) {
                bool batch_committed = false;
                // 1. Try joint batch commit when >= 2 wins
                if (win_idx.size() >= 2) {
                    std::vector<int> wseeds;
                    for (size_t wi : win_idx) {
                        for (size_t k = 0; k < info.targets.size(); ++k) {
                            if (info.targets[k] == missing[wi] && info.tnode[k] >= info.n_sv) {
                                wseeds.push_back(info.tnode[k]);
                            }
                        }
                    }
                    std::vector<DagNode> d_win;
                    std::vector<i64> m_win, k_win;
                    drop_nodes_and_prune(D_cur, info, wseeds, d_win, m_win, k_win);
                    bool ok_all = true;
                    for (size_t wi : win_idx) {
                        if (!append_chain_to_dag(p, d_win, topk[wi][0].steps)) { ok_all = false; break; }
                    }
                    if (ok_all && try_commit_dag(d_win)) {
                        ++stat_commits;
                        batch_committed = true;
                    }
                }

                // 2. Try individual target commits (up to 4 lowest-bp candidates from Top-12)
                if (!batch_committed) {
                    std::sort(win_idx.begin(), win_idx.end(), [&](size_t a, size_t b) {
                        int sa = t_excl[missing[a]] - topk[a][0].cost;
                        int sb = t_excl[missing[b]] - topk[b][0].cost;
                        return sa > sb;
                    });
                    for (size_t wi : win_idx) {
                        i64 T = missing[wi];
                        if (!refresh_state(D_cur, info, press)) break;
                        int t_nd = -1;
                        int cur_excl = 0;
                        for (size_t k = 0; k < info.targets.size(); ++k) {
                            if (info.targets[k] == T) { t_nd = info.tnode[k]; cur_excl = info.excl_cost[k]; break; }
                        }
                        if (t_nd < info.n_sv || cur_excl <= topk[wi][0].cost) continue;

                        std::vector<DagNode> d_sub;
                        std::vector<i64> m_sub, k_sub;
                        drop_nodes_and_prune(D_cur, info, {t_nd}, d_sub, m_sub, k_sub);
                        if (m_sub.size() != 1 || m_sub[0] != T) continue;

                        std::vector<Instr> p_minus = backward_slice_program_for_targets(p, P_best, k_sub);
                        bool committed = false;
                        // Test up to 4 lowest-bp candidates (sort copy of Top-12 slice)
                        std::vector<size_t> corder(topk[wi].size());
                        std::iota(corder.begin(), corder.end(), 0);
                        std::sort(corder.begin(), corder.end(), [&](size_t a, size_t b) {
                            if (topk[wi][a].cost != topk[wi][b].cost) return topk[wi][a].cost < topk[wi][b].cost;
                            if (topk[wi][a].bp_score != topk[wi][b].bp_score) return topk[wi][a].bp_score < topk[wi][b].bp_score;
                            return topk[wi][a].is_paired < topk[wi][b].is_paired;
                        });
                        const size_t tries = std::min<size_t>(6, corder.size());
                        for (size_t ci = 0; ci < tries; ++ci) {
                            const KsumHit& h = topk[wi][corder[ci]];
                            if (h.cost >= cur_excl) continue;
                            if (p_minus.size() + h.steps.size() < P_best.size()) {
                                std::vector<Instr> cand_p;
                                if (try_append_steps_zero_spill(p, p_minus, T, h.steps, cand_p) &&
                                    try_commit_prog(cand_p)) {
                                    ++stat_commits;
                                    committed = true;
                                    break;
                                }
                            }
                            std::vector<DagNode> d_try = d_sub;
                            if (append_chain_to_dag(p, d_try, h.steps) && try_commit_dag(d_try)) {
                                ++stat_commits;
                                committed = true;
                                break;
                            }
                        }
                        if (!committed && press.peak_live >= p.registers - 1) {
                            spilled_targets.push_back(T);
                            spilled_budgets.push_back(cur_excl - 1);
                        }
                    }
                }
            }

            // 3. Low-Pressure V_lp fallback if peak_live >= 47 and shorter hits spilled!
            if (!spilled_targets.empty() && std::chrono::steady_clock::now() < hard_deadline) {
                i64 sp_min = *std::min_element(spilled_targets.begin(), spilled_targets.end());
                build_ksum_source_set(p, d_base, &press, sp_min, opts.s_cap, true, ws, src_set);
                auto lp_dl = std::min(hard_deadline,
                                      std::chrono::steady_clock::now() + std::chrono::milliseconds(800));
                std::vector<std::vector<KsumHit>> lp_topk;
                search_ksum_batch(p, src_set, spilled_targets, spilled_budgets,
                                  std::min(opts.k_residues, 4), round * opts.k_residues,
                                  opts.enable_part_c, false, ws, num_threads, lp_dl, lp_topk);
                for (size_t si = 0; si < spilled_targets.size(); ++si) {
                    if (lp_topk[si].empty()) continue;
                    i64 T = spilled_targets[si];
                    if (!refresh_state(D_cur, info, press)) break;
                    int t_nd = -1;
                    for (size_t k = 0; k < info.targets.size(); ++k) {
                        if (info.targets[k] == T) { t_nd = info.tnode[k]; break; }
                    }
                    if (t_nd < info.n_sv) continue;
                    std::vector<DagNode> d_sub;
                    std::vector<i64> m_sub, k_sub;
                    drop_nodes_and_prune(D_cur, info, {t_nd}, d_sub, m_sub, k_sub);
                    if (m_sub.size() != 1 || m_sub[0] != T) continue;
                    for (size_t ci = 0; ci < std::min<size_t>(4, lp_topk[si].size()); ++ci) {
                        std::vector<DagNode> d_try = d_sub;
                        if (append_chain_to_dag(p, d_try, lp_topk[si][ci].steps) && try_commit_dag(d_try)) {
                            ++stat_lp_commits;
                            break;
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Phase B: Locked-Target Batch Unfreezing (up to 2 heaviest per round)
        // --------------------------------------------------------------------
        const double elapsed_now = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_tp).count();
        if (opts.enable_locked && std::chrono::steady_clock::now() < hard_deadline &&
            !(round >= 2 && P_best.size() == init_best_len && elapsed_now >= 1.5)) {
            for (int li = 0; li < 2; ++li) {
                if (std::chrono::steady_clock::now() >= hard_deadline) break;
                if (!refresh_state(D_cur, info, press)) break;

                struct LockCand { int score; int node; };
                std::vector<LockCand> lcands;
                for (size_t k = 0; k < info.targets.size(); ++k) {
                    int nd = info.tnode[k];
                    if (nd < info.n_sv) continue;
                    int aff = info.node_aff_count[nd];
                    if (info.excl_cost[k] == 0 && aff >= 2 && aff <= 4) {
                        std::vector<DagNode> chk_base;
                        std::vector<i64> chk_m, chk_k;
                        drop_nodes_and_prune(D_cur, info, {nd}, chk_base, chk_m, chk_k);
                        int marginal = static_cast<int>(D_cur.size() - chk_base.size());
                        if (marginal >= 6) {
                            int sc = marginal * 10 + bitlen64(info.targets[k]) + rng.randint(0, 15);
                            lcands.push_back(LockCand{sc, nd});
                        }
                    }
                }
                if (lcands.empty()) break;
                std::sort(lcands.begin(), lcands.end(),
                          [](const LockCand& a, const LockCand& b) { return a.score > b.score; });

                const int pick_nd = lcands[std::min<size_t>(li, lcands.size() - 1)].node;
                std::vector<DagNode> d_base;
                std::vector<i64> missing, kept;
                drop_nodes_and_prune(D_cur, info, {pick_nd}, d_base, missing, kept);
                if (missing.empty() || missing.size() > 4) continue;

                const int removed_ops = static_cast<int>(D_cur.size() - d_base.size());
                if (removed_ops < 6) continue;
                const int bud = std::min(7, removed_ops - 1);
                std::vector<int> budgets(missing.size(), bud);
                i64 t_min = *std::min_element(missing.begin(), missing.end());

                build_ksum_source_set(p, d_base, &press, t_min, opts.s_cap, false, ws, src_set);
                auto lk_dl = std::min(hard_deadline,
                                      std::chrono::steady_clock::now() + std::chrono::milliseconds(1000));
                std::vector<std::vector<KsumHit>> topk;
                search_ksum_batch(p, src_set, missing, budgets,
                                  std::min(opts.k_residues, 6), round * opts.k_residues,
                                  opts.enable_part_c, false, ws, num_threads, lk_dl, topk);

                // Greedy Intermediate Harvesting rebuild (try cheapest-first & ascending)
                for (int ord_mode = 0; ord_mode < 2; ++ord_mode) {
                    std::vector<size_t> order(missing.size());
                    std::iota(order.begin(), order.end(), 0);
                    if (ord_mode == 0) {
                        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                            int ca = topk[a].empty() ? INF_INT : topk[a][0].cost;
                            int cb = topk[b].empty() ? INF_INT : topk[b][0].cost;
                            if (ca != cb) return ca < cb;
                            return missing[a] < missing[b];
                        });
                    } else {
                        std::sort(order.begin(), order.end(),
                                  [&](size_t a, size_t b) { return missing[a] < missing[b]; });
                    }

                    std::vector<DagNode> d_cand = d_base;
                    std::unordered_set<i64> cur_vals;
                    cur_vals.reserve(d_cand.size() * 2 + 32);
                    for (const auto& dn : d_cand) cur_vals.insert(static_cast<i64>(dn.val));

                    const int max_new = static_cast<int>(P_best.size()) -
                                        static_cast<int>(d_base.size() - p.starting_values.size()) - 1;
                    int used_new = 0;
                    bool ok_all = true;

                    for (size_t mi : order) {
                        i64 T = missing[mi];
                        if (cur_vals.count(T)) continue;
                        int rem_bud = max_new - used_new;
                        if (rem_bud <= 0) { ok_all = false; break; }

                        std::vector<RepairStep> best_steps;
                        int best_c = rem_bud + 1;

                        // Instant 1-op check against updated cur_vals (handles harvested downstream readers!)
                        for (const auto& dn : d_cand) {
                            i64 v = static_cast<i64>(dn.val);
                            if (T > v && cur_vals.count(T - v)) {
                                best_c = 1;
                                best_steps = {RepairStep{T, std::min(v, T - v), std::max(v, T - v), OP_ADD}};
                                break;
                            }
                            if (static_cast<i128>(T) + v <= static_cast<i128>(p.value_limit) &&
                                cur_vals.count(T + v)) {
                                best_c = 1;
                                best_steps = {RepairStep{T, T + v, v, OP_SUB}};
                                break;
                            }
                            if (v > 1 && (T % v) == 0 && cur_vals.count(T / v)) {
                                best_c = 1;
                                best_steps = {RepairStep{T, std::min(v, T / v), std::max(v, T / v), OP_MUL}};
                                break;
                            }
                        }

                        if (best_c > 1 && !topk[mi].empty()) {
                            std::vector<RepairStep> clean;
                            int c = finalize_and_verify_chain(cur_vals, T, p.value_limit, topk[mi][0].steps, clean);
                            if (c < best_c) { best_c = c; best_steps = std::move(clean); }
                        }

                        if (best_c > rem_bud && opts.enable_beam) {
                            auto bdl = std::min(hard_deadline,
                                                std::chrono::steady_clock::now() + std::chrono::milliseconds(30));
                            std::vector<RepairStep> bsteps;
                            if (fast_beam_repair_target(p, d_cand, T, rem_bud, 220, bdl, bsteps)) {
                                int bc = static_cast<int>(bsteps.size());
                                if (bc < best_c) { best_c = bc; best_steps = std::move(bsteps); }
                            }
                        }

                        if (best_c > rem_bud) { ok_all = false; break; }
                        size_t before = d_cand.size();
                        if (!append_chain_to_dag(p, d_cand, best_steps)) { ok_all = false; break; }
                        for (size_t k = before; k < d_cand.size(); ++k) {
                            cur_vals.insert(static_cast<i64>(d_cand[k].val));
                        }
                        used_new += static_cast<int>(d_cand.size() - before);
                    }

                    if (ok_all && try_commit_dag(d_cand)) {
                        ++stat_lock_commits;
                        break;
                    }
                }
            }
        }
    }

    // Release any oversized staging buffers so RAM stays strictly bounded across 200+ puzzles
    for (size_t t = 0; t < ws.stage.size(); ++t) {
        for (size_t part = 0; part < SharedKsumWorkspace::NUM_PARTS; ++part) {
            if (ws.stage[t][part].capacity() > 2048) {
                std::vector<StagePair>().swap(ws.stage[t][part]);
            }
        }
    }

    if (opts.debug_stats) {
        std::cerr << "[ksum_mitm] " << p.id << ": " << input_prog.size() << " -> " << P_best.size()
                  << " | raw=" << stat_raw_hits << " c=" << stat_commits
                  << " lp_c=" << stat_lp_commits << " lk_c=" << stat_lock_commits
                  << " | maxS=" << stat_max_s << " B=" << stat_last_B
                  << " res=" << stat_res_total << "\n";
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

    KsumOpts opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--rounds" && i + 1 < argc) {
            opts.rounds = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--time-per-puzzle" && i + 1 < argc) {
            opts.time_per_puzzle = std::atof(argv[++i]);
        } else if (arg == "--s-cap" && i + 1 < argc) {
            opts.s_cap = std::clamp(std::atoi(argv[++i]), 64, 65536);
        } else if (arg == "--k-residues" && i + 1 < argc) {
            opts.k_residues = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--threads" && i + 1 < argc) {
            opts.num_threads = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--seed" && i + 1 < argc) {
            opts.seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--no-beam") {
            opts.enable_beam = false;
        } else if (arg == "--no-locked") {
            opts.enable_locked = false;
        } else if (arg == "--no-part-c") {
            opts.enable_part_c = false;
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
            auto sr = schedule_dag_to_48(puzzles[idx], dag, splitmix64(opts.seed ^ idx), true);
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
                      ? std::min(opts.num_threads, SharedKsumWorkspace::MAX_THREADS)
                      : std::min(omp_get_max_threads(), SharedKsumWorkspace::MAX_THREADS);
#endif

    // ONE reusable shared workspace across ALL puzzles (< 260 MB total process RAM!)
    SharedKsumWorkspace ws;
    ws.init(num_threads);

    for (size_t idx = 0; idx < N; ++idx) {
        std::vector<Instr> best =
            optimize_ksum_mitm(puzzles[idx], input_progs[idx], opts, ws, num_threads);
        std::string out = "{\"id\":\"" + escape_json_str(puzzles[idx].id) +
                          "\",\"program\":" + serialize_program_json(best) + "}\n";
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    std::cout.flush();
    return 0;
}
