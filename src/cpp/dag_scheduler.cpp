// Compact, fast C++17 companion tool for Milestone 3:
// Cross-Solution Recipe-Graph CP-SAT Recombiner
//
// Two JSONL stdin/stdout modes (flushed per line for streaming or batch use):
//   1. `augment`:  lifts K valid programs into Value-DAGs, forms a compact
//                  union value set U (<= max_nodes), discovers cross-solution
//                  1-op recipes (a op b = c in U) with __int128 safety, prunes
//                  to <= max_recipes while ALWAYS keeping 100% of the best
//                  program's nodes & recipes, and emits canonical Recipe Graph JSON.
//   2. `schedule`: compiles a Value-DAG [(val, p1, p2, op), ...] into a valid
//                  48-register program via schedule_dag_to_48 (Greedy Min-Live-Delta,
//                  Sethi-Ullman/Ershov DFS, Consumer-Pulling, up to 128 randomized
//                  trials, min-recompute Spill/Recompute fallback, post-schedule
//                  SSA CSE + backward DCE) and runs an exact internal self-verifier.
//
// Compile with:
//   g++ -std=c++17 -O3 -march=native src/cpp/dag_scheduler.cpp -o bin/dag_scheduler.exe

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

// ============================================================================
// 1. Core Math, Hashing, Deterministic PRNG & Exact __int128 Self-Verification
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
    inline double uniform01() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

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

// ============================================================================
// 2. Post-Schedule SSA CSE + Backward DCE & Program -> Value-DAG Lifting
// ============================================================================

static std::vector<Instr> post_cse_dce_program(const Puzzle& p, const std::vector<Instr>& prog) {
    if (prog.empty()) return prog;
    const int R = p.registers;

    std::vector<i64> targets_sorted = p.targets;
    std::sort(targets_sorted.begin(), targets_sorted.end());
    targets_sorted.erase(std::unique(targets_sorted.begin(), targets_sorted.end()), targets_sorted.end());

    auto run_dce = [&](const std::vector<Instr>& in_prog) -> std::vector<Instr> {
        const size_t m = in_prog.size();
        std::array<i64, 64> rval{};
        std::array<int, 64> last_writer{};
        last_writer.fill(-1);
        std::vector<std::pair<int, int>> parents(m, {-1, -1});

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

static std::vector<DagNode> normalize_dag_topological(const Puzzle& p, const std::vector<DagNode>& raw) {
    const size_t n_sv = p.starting_values.size();
    const size_t raw_n = raw.size();
    if (raw_n == 0) return {};

    // Check if the first n_sv nodes match starting_values directly; otherwise allow
    // unique starting values prefix by expanding/remapping to p.starting_values.
    std::vector<DagNode> aligned;
    bool direct_prefix = (raw_n >= n_sv);
    if (direct_prefix) {
        for (size_t i = 0; i < n_sv; ++i) {
            if (raw[i].op != OP_INPUT || static_cast<i64>(raw[i].val) != p.starting_values[i]) {
                direct_prefix = false;
                break;
            }
        }
    }

    if (direct_prefix) {
        aligned = raw;
    } else {
        // Map any OP_INPUT nodes by value to first matching starting_value index.
        std::unordered_map<uint64_t, uint16_t> sv_first;
        aligned.reserve(n_sv + raw_n);
        for (size_t i = 0; i < n_sv; ++i) {
            uint64_t sv = static_cast<uint64_t>(p.starting_values[i]);
            aligned.push_back(DagNode{sv, 0, 0, OP_INPUT});
            if (sv_first.find(sv) == sv_first.end()) {
                sv_first[sv] = static_cast<uint16_t>(i);
            }
        }
        std::vector<uint16_t> remap(raw_n, 0);
        for (size_t i = 0; i < raw_n; ++i) {
            if (raw[i].op == OP_INPUT) {
                auto it = sv_first.find(raw[i].val);
                if (it == sv_first.end()) return {};
                remap[i] = it->second;
            } else {
                remap[i] = static_cast<uint16_t>(aligned.size());
                aligned.push_back(raw[i]);
            }
        }
        for (size_t i = n_sv; i < aligned.size(); ++i) {
            if (aligned[i].p1 >= raw_n || aligned[i].p2 >= raw_n) return {};
            aligned[i].p1 = remap[aligned[i].p1];
            aligned[i].p2 = remap[aligned[i].p2];
        }
    }

    const size_t N = aligned.size();
    bool already_topo = true;
    for (size_t i = n_sv; i < N; ++i) {
        if (aligned[i].op > 3 || aligned[i].p1 >= N || aligned[i].p2 >= N) return {};
        if (aligned[i].p1 >= i || aligned[i].p2 >= i) already_topo = false;
    }

    if (!already_topo) {
        std::vector<std::vector<int>> adj(N);
        std::vector<int> indeg(N, 0);
        for (size_t i = n_sv; i < N; ++i) {
            int p1 = aligned[i].p1;
            int p2 = aligned[i].p2;
            if (p1 >= static_cast<int>(n_sv)) {
                adj[p1].push_back(static_cast<int>(i));
                ++indeg[i];
            }
            if (p2 != p1 && p2 >= static_cast<int>(n_sv)) {
                adj[p2].push_back(static_cast<int>(i));
                ++indeg[i];
            }
        }
        std::queue<int> q;
        for (size_t i = n_sv; i < N; ++i) {
            if (indeg[i] == 0) q.push(static_cast<int>(i));
        }
        std::vector<int> order;
        order.reserve(N);
        for (size_t i = 0; i < n_sv; ++i) order.push_back(static_cast<int>(i));
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            order.push_back(u);
            for (int v : adj[u]) {
                if (--indeg[v] == 0) q.push(v);
            }
        }
        if (order.size() != N) return {};  // Cycle detected!

        std::vector<uint16_t> new_pos(N, 0);
        for (size_t idx = 0; idx < N; ++idx) new_pos[order[idx]] = static_cast<uint16_t>(idx);

        std::vector<DagNode> reordered(N);
        for (size_t idx = 0; idx < N; ++idx) {
            DagNode dn = aligned[order[idx]];
            if (idx >= n_sv) {
                dn.p1 = new_pos[dn.p1];
                dn.p2 = new_pos[dn.p2];
            }
            reordered[idx] = dn;
        }
        aligned = std::move(reordered);
    }

    // Exact arithmetic & bounds verification of every DAG node.
    for (size_t i = n_sv; i < aligned.size(); ++i) {
        if (aligned[i].op > 3 || aligned[i].p1 >= i || aligned[i].p2 >= i) return {};
        i64 chk = 0;
        if (!eval_op_safe(aligned[i].op, static_cast<i64>(aligned[aligned[i].p1].val),
                          static_cast<i64>(aligned[aligned[i].p2].val), p.value_limit, chk)) {
            return {};
        }
        if (aligned[i].val != 0 && static_cast<uint64_t>(chk) != aligned[i].val) {
            return {};
        }
        aligned[i].val = static_cast<uint64_t>(chk);
    }
    return aligned;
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

static std::vector<DagNode> prune_dag_only_dce(const Puzzle& p, const std::vector<DagNode>& raw) {
    const size_t n_sv = p.starting_values.size();
    if (raw.size() < n_sv) return {};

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

static std::vector<DagNode> lift_program_to_dag(const Puzzle& p, const std::vector<Instr>& prog,
                                                bool dedup = true) {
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
    return dedup ? prune_and_dedup_dag(p, raw) : prune_dag_only_dce(p, raw);
}

// ============================================================================
// 3. Full 48-Register DAG Scheduler (Up to 128 Randomized Trials + Spill + CSE)
// ============================================================================

struct ScheduleResult {
    bool valid = false;
    std::vector<Instr> program;
    int peak_live = 0;
    bool used_spill = false;
    bool used_fast_path = false;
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

static int simulate_dag_order_no_spill(const Puzzle& p, const std::vector<DagNode>& dag,
                                       const std::vector<int>& order, std::vector<Instr>& prog_out) {
    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;

    std::vector<int> rem_c(N, 0);
    for (int u = n_sv; u < N; ++u) {
        ++rem_c[dag[u].p1];
        if (dag[u].p2 != dag[u].p1) ++rem_c[dag[u].p2];
    }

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
        int p1 = dag[u].p1, p2 = dag[u].p2;
        int r1 = reg_of[p1], r2 = reg_of[p2];
        int freed = 0, dead_reg = -1;
        if (--rem_c[p1] == 0) { ++freed; dead_reg = r1; }
        if (p2 != p1 && --rem_c[p2] == 0) { ++freed; if (dead_reg == -1) dead_reg = r2; }

        int peak_u = live + (freed == 0 ? 1 : 0);
        if (peak_u > peak) peak = peak_u;

        if (peak <= R) {
            int dst = dead_reg;
            if (dst == -1) {
                for (int r = 0; r < R; ++r) if (node_in_reg[r] == -1) { dst = r; break; }
            }
            if (dst == -1 || r1 < 0 || r2 < 0) {
                peak = std::max(peak, R + 1);
            } else {
                prog_out.push_back(Instr{dag[u].op, static_cast<uint8_t>(r1),
                                         static_cast<uint8_t>(r2), static_cast<uint8_t>(dst)});
                if (rem_c[p1] == 0 && r1 >= 0) { node_in_reg[r1] = -1; reg_of[p1] = -1; }
                if (p2 != p1 && rem_c[p2] == 0 && r2 >= 0) { node_in_reg[r2] = -1; reg_of[p2] = -1; }
                if (rem_c[u] > 0) { reg_of[u] = dst; node_in_reg[dst] = u; }
                else { node_in_reg[dst] = -1; reg_of[u] = -1; }
            }
        }
        live = live - freed + (rem_c[u] > 0 ? 1 : 0);
    }
    return peak;
}

static bool fast_greedy_schedule_no_spill(const Puzzle& p, const std::vector<DagNode>& dag,
                                          std::vector<Instr>& prog_out, int& peak_out) {
    peak_out = INF_INT;
    prog_out.clear();
    if (dag.empty()) return false;

    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;

    if (N == n_sv) {
        peak_out = 0;
        return verify_program_exact(p, prog_out);
    }

    std::vector<int> rem_c(N, 0);
    std::vector<int> indeg(N, 0);
    int total_edges = 0;
    for (int u = n_sv; u < N; ++u) {
        int p1 = dag[u].p1;
        int p2 = dag[u].p2;
        ++rem_c[p1];
        ++total_edges;
        if (p1 >= n_sv) ++indeg[u];
        if (p2 != p1) {
            ++rem_c[p2];
            ++total_edges;
            if (p2 >= n_sv) ++indeg[u];
        }
    }
    std::vector<int> init_fanout = rem_c;

    std::vector<int> off(N + 1, 0);
    for (int i = 0; i < N; ++i) off[i + 1] = off[i] + rem_c[i];
    std::vector<int> csr(static_cast<size_t>(total_edges));
    std::vector<int> cur_pos = off;
    for (int u = n_sv; u < N; ++u) {
        int p1 = dag[u].p1;
        int p2 = dag[u].p2;
        csr[cur_pos[p1]++] = u;
        if (p2 != p1) csr[cur_pos[p2]++] = u;
    }

    std::vector<int> ready;
    ready.reserve(N);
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
    if (peak > R) {
        peak_out = peak;
        return false;
    }

    for (int u = n_sv; u < N; ++u) {
        if (indeg[u] == 0) ready.push_back(u);
    }

    prog_out.reserve(static_cast<size_t>(N - n_sv));

    while (!ready.empty()) {
        int best_pos = 0;
        double best_key = 1e30;
        const size_t rsz = ready.size();

        for (size_t idx = 0; idx < rsz; ++idx) {
            int u = ready[idx];
            int p1 = dag[u].p1;
            int p2 = dag[u].p2;
            int freed = (rem_c[p1] == 1 ? 1 : 0) + ((p2 != p1 && rem_c[p2] == 1) ? 1 : 0);
            int stays = (rem_c[u] > 0 ? 1 : 0);
            int delta = stays - freed;
            int peak_u = live + (freed == 0 ? 1 : 0);
            int min_prem = (rem_c[p1] < rem_c[p2]) ? rem_c[p1] : rem_c[p2];
            int sum_prem = rem_c[p1] + ((p2 != p1) ? rem_c[p2] : 0);
            int pfan = init_fanout[p1] + ((p2 != p1) ? init_fanout[p2] : 0);

            double key = delta * 1000.0 + min_prem * 14.0 + sum_prem * 2.0 -
                         static_cast<double>(pfan) * 0.4 + static_cast<double>(rem_c[u]) * 1.5;
            if (peak_u > R) key += 100000.0 * (peak_u - R);

            if (key < best_key) {
                best_key = key;
                best_pos = static_cast<int>(idx);
            }
        }

        int u = ready[best_pos];
        ready[best_pos] = ready.back();
        ready.pop_back();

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
        if (peak > R) {
            peak_out = peak;
            prog_out.clear();
            return false;
        }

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
            peak_out = std::max(peak, R + 1);
            prog_out.clear();
            return false;
        }

        prog_out.push_back(Instr{dag[u].op, static_cast<uint8_t>(r1),
                                 static_cast<uint8_t>(r2), static_cast<uint8_t>(dst)});
        if (rem_c[p1] == 0) {
            node_in_reg[r1] = -1;
            reg_of[p1] = -1;
        }
        if (p2 != p1 && rem_c[p2] == 0) {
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
        live = live - freed + (rem_c[u] > 0 ? 1 : 0);

        for (int e = off[u]; e < off[u + 1]; ++e) {
            int v = csr[e];
            if (--indeg[v] == 0) ready.push_back(v);
        }
    }

    peak_out = peak;
    if (static_cast<int>(prog_out.size()) != N - n_sv) {
        prog_out.clear();
        return false;
    }
    return true;
}

static ScheduleResult schedule_pruned_dag_stage2(const Puzzle& p, const std::vector<DagNode>& dag,
                                                 u64 rng_seed, int max_trials, bool allow_spill,
                                                 Stage2Diag* diag_out = nullptr,
                                                 const std::vector<i64>& anchor_values = {}) {
    ScheduleResult out;
    if (dag.empty()) return out;

    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;

    if (N == n_sv) {
        out.valid = verify_program_exact(p, {});
        out.peak_live = 0;
        out.used_fast_path = true;
        return out;
    }

    {
        std::vector<Instr> fast_prog;
        int fast_peak = INF_INT;
        if (fast_greedy_schedule_no_spill(p, dag, fast_prog, fast_peak) &&
            verify_program_exact(p, fast_prog)) {
            out.valid = true;
            out.program = std::move(fast_prog);
            out.peak_live = fast_peak;
            out.used_spill = false;
            out.used_fast_path = true;
            return out;
        }
    }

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

    std::vector<int> ershov(N, 1);
    std::vector<int> cone_sz(N, 0);
    for (int u = n_sv; u < N; ++u) {
        int e1 = ershov[dag[u].p1];
        int e2 = ershov[dag[u].p2];
        ershov[u] = (e1 == e2) ? (e1 + 1) : std::max(e1, e2);
        cone_sz[u] = 1 + cone_sz[dag[u].p1] + ((dag[u].p2 != dag[u].p1) ? cone_sz[dag[u].p2] : 0);
        if (cone_sz[u] > 10000) cone_sz[u] = 10000;
    }

    std::vector<int> dist_to_leaf(N, INF_INT);
    for (int u = N - 1; u >= 0; --u) {
        if (init_rem_consumers[u] == 0) {
            dist_to_leaf[u] = 0;
        } else {
            int md = INF_INT;
            for (int c : consumers[u]) {
                if (dist_to_leaf[c] + 1 < md) md = dist_to_leaf[c] + 1;
            }
            dist_to_leaf[u] = md;
        }
    }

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

    auto build_greedy_order = [&](int mode, FastRng& rng, double noise_scale) -> std::vector<int> {
        std::vector<int> indeg(N, 0);
        std::vector<int> rem_c = init_rem_consumers;
        std::vector<int> ready_age(N, 0);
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
        int step_tick = 1;

        while (!ready.empty()) {
            int best_pos = 0;
            double best_key = 1e30;

            for (size_t idx = 0; idx < ready.size(); ++idx) {
                int u = ready[idx];
                int p1 = dag[u].p1;
                int p2 = dag[u].p2;
                int freed = (rem_c[p1] == 1 ? 1 : 0) + ((p2 != p1 && rem_c[p2] == 1) ? 1 : 0);
                int stays = (rem_c[u] > 0 ? 1 : 0);
                int delta = stays - freed;
                int peak_u = live + (freed == 0 ? 1 : 0);
                int min_prem = std::min(rem_c[p1], rem_c[p2]);
                int sum_prem = rem_c[p1] + ((p2 != p1) ? rem_c[p2] : 0);
                int parent_fanout = init_rem_consumers[p1] + ((p2 != p1) ? init_rem_consumers[p2] : 0);

                double key = 0.0;
                if (peak_u > R) key += 100000.0 * (peak_u - R);

                if (mode == 0) {
                    key += delta * 1000.0 + min_prem * 14.0 + sum_prem * 2.0 -
                           static_cast<double>(parent_fanout) * 0.4 +
                           static_cast<double>(rem_c[u]) * 1.5;
                } else if (mode == 1) {
                    bool is_leaf = (rem_c[u] == 0);
                    double leaf_bonus = is_leaf ? -1600.0 : 0.0;
                    double chain_pull = static_cast<double>(std::min(dist_to_leaf[u], 16)) * 28.0;
                    double recency_pull = -static_cast<double>(ready_age[u]) * 1.8;
                    key += delta * 1200.0 + leaf_bonus + chain_pull + recency_pull + min_prem * 12.0;
                } else if (mode == 2) {
                    double pressure = (live >= R - 8) ? 2200.0 : 450.0;
                    key += delta * pressure - static_cast<double>(ershov[u]) * 45.0 +
                           min_prem * 8.0 + static_cast<double>(rem_c[u]) * 1.0;
                } else {
                    double pressure = (live >= R - 6) ? 2600.0 : 900.0;
                    key += delta * pressure + min_prem * 10.0 +
                           static_cast<double>(std::min(dist_to_leaf[u], 12)) * 6.0 +
                           static_cast<double>(rem_c[u]) * 1.2 + rand_tie[u] * 140.0;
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

            ++step_tick;
            for (int v : consumers[u]) {
                if (--indeg[v] == 0) {
                    ready_age[v] = step_tick;
                    ready.push_back(v);
                }
            }
        }
        return order;
    };

    auto build_dfs_order = [&](bool heavy_first) -> std::vector<int> {
        std::vector<int> roots;
        for (int u = n_sv; u < N; ++u) {
            if (init_rem_consumers[u] == 0) roots.push_back(u);
        }
        std::sort(roots.begin(), roots.end(), [&](int a, int b) {
            if (ershov[a] != ershov[b]) {
                return heavy_first ? (ershov[a] > ershov[b]) : (ershov[a] < ershov[b]);
            }
            return heavy_first ? (cone_sz[a] > cone_sz[b]) : (cone_sz[a] < cone_sz[b]);
        });
        std::vector<uint8_t> vis(N, 0);
        for (int i = 0; i < n_sv; ++i) vis[i] = 1;
        std::vector<int> order;
        order.reserve(N - n_sv);

        std::vector<std::pair<int, uint8_t>> stk;
        stk.reserve(N);
        auto run_dfs = [&](int start) {
            if (vis[start]) return;
            stk.push_back({start, 0});
            while (!stk.empty()) {
                auto [u, state] = stk.back();
                stk.pop_back();
                if (state == 0) {
                    if (vis[u]) continue;
                    stk.push_back({u, 1});
                    int p1 = dag[u].p1;
                    int p2 = dag[u].p2;
                    if (p1 != p2) {
                        bool p1_first = heavy_first ? (ershov[p1] >= ershov[p2]) : (ershov[p1] <= ershov[p2]);
                        if (p1_first) {
                            if (!vis[p2]) stk.push_back({p2, 0});
                            if (!vis[p1]) stk.push_back({p1, 0});
                        } else {
                            if (!vis[p1]) stk.push_back({p1, 0});
                            if (!vis[p2]) stk.push_back({p2, 0});
                        }
                    } else {
                        if (!vis[p1]) stk.push_back({p1, 0});
                    }
                } else {
                    if (!vis[u]) {
                        vis[u] = 1;
                        order.push_back(u);
                    }
                }
            }
        };
        for (int r : roots) run_dfs(r);
        for (int u = n_sv; u < N; ++u) if (!vis[u]) run_dfs(u);
        return order;
    };

    int best_peak = INF_INT;
    std::vector<int> best_order;
    std::vector<int> second_best_order;
    int anchor_best_peak = INF_INT;
    std::vector<int> anchor_best_order;
    std::vector<int> pull_order;
    std::vector<int> dfs_heavy_order;
    std::vector<Instr> cand_prog;

    auto try_order = [&](const std::vector<int>& ord, bool is_anchor = false) -> bool {
        if (static_cast<int>(ord.size()) != N - n_sv) return false;
        int pk = simulate_order_no_spill(ord, cand_prog);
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
            out.peak_live = pk;
            out.used_spill = false;
            out.used_fast_path = false;
            out.used_anchor = is_anchor;
            return true;
        }
        return false;
    };

    FastRng rng(rng_seed ^ splitmix64(static_cast<u64>(N * 131 + p.targets.size())));
    dfs_heavy_order = build_dfs_order(true);
    if (try_order(dfs_heavy_order)) return out;
    pull_order = build_greedy_order(1, rng, 0.0);
    if (try_order(pull_order)) return out;
    if (try_order(build_dfs_order(false))) return out;
    if (try_order(build_greedy_order(2, rng, 0.0))) return out;
    {
        std::vector<int> chrono_ord;
        chrono_ord.reserve(N - n_sv);
        for (int u = n_sv; u < N; ++u) chrono_ord.push_back(u);
        if (try_order(chrono_ord)) return out;
    }
    if (try_order(build_greedy_order(0, rng, 0.0))) return out;

    // Upgrade 2A: Incumbent-Anchored Schedule Trials (4 deterministic trials BEFORE random trials)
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
            // Propagate minimum downstream anchor_pos to brand-new spliced ancestors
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
                        int delta = stays - freed;
                        int peak_u = live + (freed == 0 ? 1 : 0);
                        double ap_val = static_cast<double>(
                            anchor_pos[u] == INF_INT ? 1000000 : anchor_pos[u]);

                        double key = 0.0;
                        if (amode == 0) {
                            // Trial 1: Pure anchor_pos tie-broken by min live delta
                            key = ap_val * 100.0 + static_cast<double>(delta) * 10.0 +
                                  (rem_c[u] == 0 ? -1.0 : 0.0);
                        } else if (amode == 1) {
                            // Trial 2: Live-safe hybrid (freed >= 2, or freed == 1 when live >= R - 3)
                            if (peak_u > R) key += 1e8 * static_cast<double>(peak_u - R);
                            if (freed >= 2) {
                                key += -2e7 + static_cast<double>(delta) * 1000.0 + ap_val;
                            } else if (freed == 1 && live >= R - 3) {
                                key += -1e7 + static_cast<double>(delta) * 1000.0 + ap_val;
                            } else {
                                key += ap_val * 100.0 + static_cast<double>(delta) * 10.0;
                            }
                        } else if (amode == 2) {
                            // Trial 3: Peak-aware anchor (prefer completing active cone rem_c == 1)
                            if (peak_u > R) key += 1e8 * static_cast<double>(peak_u - R);
                            double pressure = (live >= R - 5) ? 45.0 : 10.0;
                            double cone_bonus = static_cast<double>(freed) * 14.0 +
                                                (rem_c[u] == 0 ? 8.0 : 0.0);
                            key += ap_val * 4.0 + static_cast<double>(delta) * pressure - cone_bonus;
                        } else {
                            // Trial 4: Anchor + Ershov tie-break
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

            for (int amode = 0; amode < 4; ++amode) {
                if (try_order(build_anchor_order(amode), true)) return out;
            }
        }
    }

    for (int trial = 0; trial < max_trials; ++trial) {
        double noise = 0.15 + 0.14 * static_cast<double>(trial % 12);
        if (try_order(build_greedy_order(3, rng, noise))) return out;
    }

    // Stage 2.5: Bottleneck Live-Range Squeezing Pass (zero-spill, when R < best_peak <= R + 12)
    if (best_peak > R && best_peak <= R + 12 && !best_order.empty()) {
        std::vector<int> cur_ord = best_order;
        const int M = static_cast<int>(cur_ord.size());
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

        for (int sq_iter = 0; sq_iter < 160 && cur_pk > R && t_lo >= 0; ++sq_iter) {
            for (int t = 0; t < M; ++t) pos_of[cur_ord[t]] = t;
            bool moved = false;

            // Move A: Pull last consumer of a node live across [t_lo..t_hi] before t_lo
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

            // Move B: Defer a live-range opener defined before t_lo to after t_hi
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

    // Upgrade 2B — Stage 2.6: Bottleneck-Window Local Search (when R < best_peak <= R + 6, <= 8 ms)
    if (best_peak > R && best_peak <= R + 6 && !best_order.empty()) {
        const auto ls_start = std::chrono::steady_clock::now();
        const int M = static_cast<int>(best_order.size());

        struct LsEval {
            int peak = INF_INT;
            int peak_cnt = INF_INT;
            int excess_sum = INF_INT;
            int pk_lo = -1, pk_hi = -1;
            int ov_lo = -1, ov_hi = -1;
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
            ev.peak = pk;
            ev.peak_cnt = pk_c;
            ev.excess_sum = ex;
            for (int t = 0; t < M; ++t) {
                if (lv_buf[t] == pk) {
                    ev.pk_lo = t;
                    ev.pk_hi = t;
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

        // Try up to 2 seed orders: best_order, plus anchor_best_order if distinct & close to R
        std::vector<std::pair<std::vector<int>, bool>> ls_seeds;
        ls_seeds.push_back({best_order, false});
        if (!anchor_best_order.empty() && anchor_best_order != best_order &&
            anchor_best_peak <= R + 6) {
            ls_seeds.push_back({anchor_best_order, true});
        }

        std::vector<int> pos_of(N, -1);
        std::vector<int> lv_cur;
        std::vector<int> lv_tmp;
        std::vector<uint8_t> in_blk(N, 0);
        std::vector<int> blk_nodes;
        blk_nodes.reserve(8);
        std::vector<int> trial_ord;
        trial_ord.reserve(M);

        for (auto& seed_pair : ls_seeds) {
            std::vector<int> cur_ord = seed_pair.first;
            bool seed_is_anchor = seed_pair.second;
            LsEval cur_ev = eval_ls_order(cur_ord, lv_cur);

            for (int ls_iter = 0; ls_iter < 180 && cur_ev.peak > R && cur_ev.pk_lo >= 0; ++ls_iter) {
                auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - ls_start).count();
                if (elapsed_us >= 8000) break;  // Hard deterministic 8 ms cap

                for (int t = 0; t < M; ++t) pos_of[cur_ord[t]] = t;

                LsEval best_cand_ev = cur_ev;
                std::vector<int> best_cand_ord;
                int evals_done = 0;
                const int MAX_EVALS_PER_ITER = 48;

                // Evaluate moving a small topologically-closed block B to dest_t (pull before w_lo)
                auto try_pull_block = [&](int target_u, int dest_t) {
                    if (evals_done >= MAX_EVALS_PER_ITER) return;
                    int pu = pos_of[target_u];
                    if (dest_t < 0 || dest_t >= pu) return;
                    blk_nodes.clear();
                    int stk[16];
                    int top = 0;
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

                // Evaluate delaying a small topologically-closed block D to after dest_t (delay after w_hi)
                auto try_delay_block = [&](int source_u, int dest_t) {
                    if (evals_done >= MAX_EVALS_PER_ITER) return;
                    int pu = pos_of[source_u];
                    if (pu < 0 || dest_t <= pu || dest_t >= M) return;
                    blk_nodes.clear();
                    int stk[16];
                    int top = 0;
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

                // Test bottleneck windows: primary peak window [pk_lo, pk_hi] and overflow window [ov_lo, ov_hi]
                std::array<std::pair<int, int>, 2> win_list = {{
                    {cur_ev.pk_lo, cur_ev.pk_hi},
                    {cur_ev.ov_lo, cur_ev.ov_hi}
                }};
                int n_win = (cur_ev.ov_lo >= 0 &&
                             (cur_ev.ov_lo != cur_ev.pk_lo || cur_ev.ov_hi != cur_ev.pk_hi)) ? 2 : 1;

                for (int wi = 0; wi < n_win && evals_done < MAX_EVALS_PER_ITER; ++wi) {
                    int w_lo = win_list[wi].first;
                    int w_hi = win_list[wi].second;
                    if (w_lo < 0) continue;

                    // 1. Pull last consumer (plus <=3-node ancestor cone) of spanning nodes before w_lo
                    for (int t = 0; t < w_lo && evals_done < MAX_EVALS_PER_ITER; ++t) {
                        int u = cur_ord[t];
                        if (consumers[u].empty()) continue;
                        int last_c = -1, last_ct = -1;
                        int late_cnt = 0;
                        for (int c : consumers[u]) {
                            int pc = pos_of[c];
                            if (pc >= w_lo) ++late_cnt;
                            if (pc > last_ct) { last_ct = pc; last_c = c; }
                        }
                        if (late_cnt == 1 && last_c >= 0 && last_ct >= w_lo) {
                            try_pull_block(last_c, w_lo);
                        }
                    }

                    // 2. Delay opener nodes born before w_lo (plus <=3-node descendant cone) to after w_hi
                    for (int t = w_lo - 1; t >= 0 && evals_done < MAX_EVALS_PER_ITER; --t) {
                        int u = cur_ord[t];
                        if (consumers[u].empty()) continue;
                        int last_ct = -1;
                        for (int c : consumers[u]) last_ct = std::max(last_ct, pos_of[c]);
                        if (last_ct > w_hi) {
                            int dest = std::min(M - 1, w_hi);
                            try_delay_block(u, dest);
                        }
                    }

                    // 3. Reorder inside [w_lo, w_hi]: pull freeing nodes to w_lo
                    for (int t = w_lo + 1; t <= w_hi && evals_done < MAX_EVALS_PER_ITER; ++t) {
                        int u = cur_ord[t];
                        int p1 = dag[u].p1, p2 = dag[u].p2;
                        int earliest = 0;
                        if (p1 >= n_sv) earliest = std::max(earliest, pos_of[p1] + 1);
                        if (p2 >= n_sv) earliest = std::max(earliest, pos_of[p2] + 1);
                        if (earliest <= w_lo) {
                            try_pull_block(u, w_lo);
                        }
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

    auto run_spill_on_order = [&](const std::vector<int>& order) -> std::vector<Instr> {
        if (static_cast<int>(order.size()) != N - n_sv) return {};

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

        int spill_ok = 1;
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
            for (int r = 0; r < R; ++r) {
                if (node_in_reg[r] == -1 && !(pinned_mask & (1ULL << r))) return r;
            }
            for (int r = 0; r < R; ++r) {
                if (pinned_mask & (1ULL << r)) continue;
                int nd = node_in_reg[r];
                if (nd >= n_sv && next_use_after(nd, cur_step) == INF_INT) return r;
            }
            int best_r = -1;
            double best_evict_score = 1e30;
            for (int r = 0; r < R; ++r) {
                if (pinned_mask & (1ULL << r)) continue;
                int nd = node_in_reg[r];
                if (nd < n_sv) continue;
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
            if (!spill_ok) return -1;
            if (reg_of[u] >= 0) return reg_of[u];
            if (u < n_sv || depth > 42 || static_cast<int>(spill_prog.size()) >= MAX_INSTRUCTIONS - 32) {
                spill_ok = 0;
                return -1;
            }
            int p1 = dag[u].p1;
            int p2 = dag[u].p2;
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

            int dst = -1;
            if (!(pinned_mask & (1ULL << r1)) && next_use_after(p1, cur_step) == INF_INT) {
                dst = r1;
            } else if (!(pinned_mask & (1ULL << r2)) && next_use_after(p2, cur_step) == INF_INT) {
                dst = r2;
            } else {
                u64 pin_both = pinned_mask | (1ULL << r1) | (1ULL << r2);
                dst = pick_victim_reg(pin_both, cur_step);
                if (dst < 0) {
                    if (!(pinned_mask & (1ULL << r1)) && p1 >= n_sv) dst = r1;
                    else if (!(pinned_mask & (1ULL << r2)) && p2 >= n_sv) dst = r2;
                    else dst = pick_victim_reg(pinned_mask, cur_step);
                }
            }
            if (dst < 0) {
                spill_ok = 0;
                return -1;
            }
            spill_prog.push_back(Instr{dag[u].op, static_cast<uint8_t>(r1),
                                       static_cast<uint8_t>(r2), static_cast<uint8_t>(dst)});
            int old_nd = node_in_reg[dst];
            if (old_nd >= 0) reg_of[old_nd] = -1;
            node_in_reg[dst] = u;
            reg_of[u] = dst;
            return dst;
        };

        for (int step = 0; step < static_cast<int>(order.size()) && spill_ok; ++step) {
            int u = order[step];
            if (reg_of[u] >= 0) continue;
            int d = ensure_in_reg(u, base_pinned, step, 0);
            if (d < 0) break;
            if (next_use_after(u, step) == INF_INT) {
                node_in_reg[d] = -1;
                reg_of[u] = -1;
            }
        }
        if (spill_ok && verify_program_exact(p, spill_prog)) return spill_prog;
        return {};
    };

    std::vector<Instr> sp_best = run_spill_on_order(best_order);
    if (!pull_order.empty() && pull_order != best_order) {
        auto sp2 = run_spill_on_order(pull_order);
        if (!sp2.empty() && (sp_best.empty() || sp2.size() < sp_best.size())) {
            sp_best = std::move(sp2);
        }
    }
    if (!dfs_heavy_order.empty() && dfs_heavy_order != best_order && dfs_heavy_order != pull_order) {
        auto sp3 = run_spill_on_order(dfs_heavy_order);
        if (!sp3.empty() && (sp_best.empty() || sp3.size() < sp_best.size())) {
            sp_best = std::move(sp3);
        }
    }
    if (!sp_best.empty()) {
        out.valid = true;
        out.program = std::move(sp_best);
        out.peak_live = best_peak;
        out.used_spill = true;
        out.used_fast_path = false;
    }
    return out;
}

// Stage 2.8: Fast 1-Op Live-Range Splitting (Rematerialization) to break peak_live == R+1..R+3
static ScheduleResult try_remat_split_to_48(
    const Puzzle& p,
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
        std::vector<int> live_at, last_use;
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
        std::vector<int> init_fc = rem_c;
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
            live = live - freed + (init_fc[u] > 0 ? 1 : 0);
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
            int pk = simulate_dag_order_no_spill(p, cur_dag, chrono_ord, prog);
            if (pk <= R && verify_program_exact(p, prog)) {
                sr.valid = true; sr.program = std::move(prog); sr.peak_live = pk;
                sr.used_spill = false; sr.remat_clones = clones_used;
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
                int pk = simulate_dag_order_no_spill(p, cand_dag, chrono_ord, prog);
                if (pk <= R && verify_program_exact(p, prog)) {
                    sr.valid = true; sr.program = std::move(prog); sr.peak_live = pk;
                    sr.used_spill = false; sr.remat_clones = clones_used + (sc.reparent_only ? 0 : 1);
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
            auto sq = schedule_pruned_dag_stage2(p, cur_dag, rng_seed ^ static_cast<u64>(clones_used * 97 + 13), 32, false);
            if (sq.valid && !sq.used_spill && verify_program_exact(p, sq.program)) {
                sq.remat_clones = clones_used;
                return sq;
            }
        }
    }
    return sr;
}

static ScheduleResult schedule_dag_to_48(const Puzzle& p, const std::vector<DagNode>& raw_dag,
                                         u64 rng_seed = 42, int max_trials = 128,
                                         bool run_post_opt = true, int max_remat_clones = 0,
                                         const std::vector<i64>& anchor_values = {}) {
    auto finalize = [&](ScheduleResult sr) -> ScheduleResult {
        if (!sr.valid) return sr;
        if (run_post_opt) {
            auto opt = post_cse_dce_program(p, sr.program);
            if (opt.size() < sr.program.size() && verify_program_exact(p, opt)) {
                sr.program = std::move(opt);
            }
        }
        if (!verify_program_exact(p, sr.program)) {
            sr.valid = false;
            sr.program.clear();
        }
        return sr;
    };

    std::vector<DagNode> norm = normalize_dag_topological(p, raw_dag);
    if (norm.empty()) return {};

    std::vector<DagNode> dedup = prune_and_dedup_dag(p, norm);
    if (dedup.empty()) return {};

    // Stage 1: Fast Greedy Min-Live-Delta (0-spill)
    {
        std::vector<Instr> fast_prog;
        int fast_peak = INF_INT;
        if (fast_greedy_schedule_no_spill(p, dedup, fast_prog, fast_peak) &&
            verify_program_exact(p, fast_prog)) {
            ScheduleResult sr;
            sr.valid = true;
            sr.program = std::move(fast_prog);
            sr.peak_live = fast_peak;
            sr.used_spill = false;
            sr.used_fast_path = true;
            return finalize(std::move(sr));
        }
    }

    // Stage 2: Full Multi-Heuristic + Anchor Trials + Stage 2.5/2.6 Bottleneck Local Search (no-spill)
    Stage2Diag diag;
    auto r1 = schedule_pruned_dag_stage2(p, dedup, rng_seed, max_trials, false, &diag, anchor_values);
    if (r1.valid) return finalize(std::move(r1));

    // Stage 2.8: Upgraded 1-Op Live-Range Splitting (Rematerialization, max_clones <= 4)
    if (max_remat_clones > 0 && diag.best_peak > p.registers && !diag.best_order.empty()) {
        int lim = std::min(4, max_remat_clones);
        auto rm = try_remat_split_to_48(p, dedup, diag.best_order, lim, rng_seed);
        if (rm.valid) return finalize(std::move(rm));
        if (!diag.second_best_order.empty()) {
            auto rm2 = try_remat_split_to_48(p, dedup, diag.second_best_order, lim, rng_seed ^ 0x9999ULL);
            if (rm2.valid) return finalize(std::move(rm2));
        }
        if (!diag.anchor_best_order.empty() &&
            diag.anchor_best_order != diag.best_order &&
            diag.anchor_best_order != diag.second_best_order) {
            auto rm3 = try_remat_split_to_48(p, dedup, diag.anchor_best_order, lim, rng_seed ^ 0x5A5A5A5AULL);
            if (rm3.valid) {
                rm3.used_anchor = true;
                return finalize(std::move(rm3));
            }
        }
    }

    // Also try no-dedup DCE DAG if distinct
    std::vector<DagNode> nodedup = prune_dag_only_dce(p, norm);
    if (!nodedup.empty() && nodedup.size() != dedup.size()) {
        auto r2 = schedule_pruned_dag_stage2(p, nodedup, rng_seed ^ 0x55AA55AAULL, max_trials, false, nullptr, anchor_values);
        if (r2.valid) return finalize(std::move(r2));
    }

    // Stage 3: Min-Recompute Spill/Recompute fallback
    auto s1 = schedule_pruned_dag_stage2(p, dedup, rng_seed, max_trials, true, nullptr, anchor_values);
    if (!nodedup.empty() && nodedup.size() != dedup.size()) {
        auto s2 = schedule_pruned_dag_stage2(p, nodedup, rng_seed ^ 0x55AA55AAULL, max_trials, true, nullptr, anchor_values);
        if (s2.valid && (!s1.valid || s2.program.size() < s1.program.size())) {
            return finalize(std::move(s2));
        }
    }
    return finalize(std::move(s1));
}

// ============================================================================
// 4. Cross-Solution Recipe-Graph Augmentation & Pruning (`augment` mode)
// ============================================================================

struct FastValMap {
    static constexpr size_t CAP = 32768;  // Power of 2, > 10x max_nodes (<= 3000)
    static constexpr size_t MASK = CAP - 1;
    std::array<uint64_t, CAP> keys{};
    std::array<int32_t, CAP> vals{};

    void clear() {
        vals.fill(-1);
    }

    inline void insert(uint64_t k, int32_t v) {
        size_t idx = static_cast<size_t>(splitmix64(k)) & MASK;
        while (vals[idx] != -1) {
            if (keys[idx] == k) return;
            idx = (idx + 1) & MASK;
        }
        keys[idx] = k;
        vals[idx] = v;
    }

    inline int32_t find(uint64_t k) const {
        size_t idx = static_cast<size_t>(splitmix64(k)) & MASK;
        while (vals[idx] != -1) {
            if (keys[idx] == k) return vals[idx];
            idx = (idx + 1) & MASK;
        }
        return -1;
    }
};

struct RecipeEntry {
    uint16_t a = 0;
    uint16_t b = 0;
    uint8_t op = 0;
    uint16_t out = 0;
    bool is_best = false;
    bool is_orig = false;
    int orig_freq = 0;
    double score = 0.0;
};

static inline u64 pack_recipe_key(uint16_t a, uint16_t b, uint8_t op, uint16_t out) {
    if ((op == OP_ADD || op == OP_MUL) && a > b) std::swap(a, b);
    return (static_cast<u64>(out) << 34) |
           (static_cast<u64>(op) << 32) |
           (static_cast<u64>(a) << 16) |
           static_cast<u64>(b);
}

static void compute_prog_step_metrics(const Puzzle& p, const std::vector<Instr>& prog,
                                      int& ft_step_out, int& half_step_out) {
    ft_step_out = 0;
    half_step_out = 0;
    const int R = p.registers;
    if (R <= 0 || R > 64 || static_cast<int>(p.starting_values.size()) > R) return;
    std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());
    std::unordered_set<i64> rem;
    for (i64 t : p.targets) {
        if (!sv_set.count(t)) rem.insert(t);
    }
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

struct LiftedProg {
    int orig_idx = 0;
    int prog_len = 0;
    int ft_step = 0;
    int half_step = 0;
    bool is_prefix_adv = false;
    std::vector<Instr> prog;
    std::vector<DagNode> dag;
    std::vector<int> depth;
    std::unordered_set<uint64_t> val_set;
    u64 sig = 0;
};

struct AugmentResult {
    bool valid = false;
    std::string error;
    int num_start_unique = 0;
    std::vector<uint64_t> nodes;
    std::vector<int> target_node_ids;
    std::vector<RecipeEntry> recipes;
    int incumbent_len = 0;
    int incumbent_dag_len = 0;
    std::vector<int> incumbent_node_ids;
    std::vector<int> incumbent_recipe_ids;
    std::vector<int> incumbent_ranks;  // length == nodes.size()
    std::vector<Instr> incumbent_program;
    int num_input_programs = 0;
    int num_valid_programs = 0;
    int num_selected_programs = 0;
    int num_orig_recipes = 0;
    int num_cross_recipes = 0;
    int num_bridge_nodes = 0;
    int num_bridge_recipes = 0;
};

static AugmentResult augment_recipe_graph(
    const Puzzle& p,
    const std::vector<std::vector<Instr>>& input_progs,
    int max_nodes,
    int max_recipes,
    int max_programs,
    int max_cross_per_node
) {
    AugmentResult res;
    res.num_input_programs = static_cast<int>(input_progs.size());
    max_nodes = std::max(32, std::min(max_nodes, 3000));
    max_recipes = std::max(64, std::min(max_recipes, 30000));
    max_programs = std::max(1, std::min(max_programs, 48));
    max_cross_per_node = std::max(0, std::min(max_cross_per_node, 64));

    // Step 1: Validate & lift all input programs
    std::vector<LiftedProg> lifted;
    lifted.reserve(input_progs.size());
    std::unordered_map<u64, size_t> sig_to_idx;

    for (size_t k = 0; k < input_progs.size(); ++k) {
        if (!verify_program_exact(p, input_progs[k])) continue;
        auto dag = lift_program_to_dag(p, input_progs[k], true);
        if (dag.empty()) continue;

        LiftedProg lp;
        lp.orig_idx = static_cast<int>(k);
        lp.prog_len = static_cast<int>(input_progs[k].size());
        compute_prog_step_metrics(p, input_progs[k], lp.ft_step, lp.half_step);
        lp.prog = input_progs[k];
        lp.dag = std::move(dag);

        const size_t n_sv = p.starting_values.size();
        lp.depth.assign(lp.dag.size(), 0);
        std::vector<u64> rkeys;
        rkeys.reserve(lp.dag.size());
        for (size_t i = 0; i < lp.dag.size(); ++i) {
            lp.val_set.insert(lp.dag[i].val);
            if (i >= n_sv) {
                lp.depth[i] = 1 + std::max(lp.depth[lp.dag[i].p1], lp.depth[lp.dag[i].p2]);
                uint64_t v1 = lp.dag[lp.dag[i].p1].val;
                uint64_t v2 = lp.dag[lp.dag[i].p2].val;
                if ((lp.dag[i].op == OP_ADD || lp.dag[i].op == OP_MUL) && v1 > v2) std::swap(v1, v2);
                u64 rk = splitmix64(lp.dag[i].val) ^
                         splitmix64(v1 ^ 0x123456789abcdef0ULL) ^
                         splitmix64(v2 ^ 0xfedcba9876543210ULL) ^
                         splitmix64(static_cast<u64>(lp.dag[i].op) + 17ULL);
                rkeys.push_back(rk);
            }
        }
        std::sort(rkeys.begin(), rkeys.end());
        u64 h = splitmix64(static_cast<u64>(rkeys.size()) + 1ULL);
        for (u64 rk : rkeys) h = splitmix64(h ^ rk);
        lp.sig = h;

        auto it = sig_to_idx.find(h);
        if (it == sig_to_idx.end()) {
            sig_to_idx[h] = lifted.size();
            lifted.push_back(std::move(lp));
        } else {
            LiftedProg& existing = lifted[it->second];
            if (lp.prog_len < existing.prog_len ||
                (lp.prog_len == existing.prog_len && lp.dag.size() < existing.dag.size())) {
                existing = std::move(lp);
            }
        }
    }

    res.num_valid_programs = static_cast<int>(lifted.size());
    if (lifted.empty()) {
        res.valid = false;
        res.error = "No valid input programs provided.";
        return res;
    }

    // Step 2: Pick best (shortest) program as index 0
    size_t best_idx = 0;
    for (size_t i = 1; i < lifted.size(); ++i) {
        if (lifted[i].prog_len < lifted[best_idx].prog_len ||
            (lifted[i].prog_len == lifted[best_idx].prog_len &&
             lifted[i].dag.size() < lifted[best_idx].dag.size()) ||
            (lifted[i].prog_len == lifted[best_idx].prog_len &&
             lifted[i].dag.size() == lifted[best_idx].dag.size() &&
             lifted[i].orig_idx < lifted[best_idx].orig_idx)) {
            best_idx = i;
        }
    }

    // Step 3: Diversity-aware greedy selection with Prefix-Advantage priority:
    //         ALWAYS keep best_idx first, then maximize novelty (+ 0.35 bonus for clean-prefix
    //         donors with half_step < inc_half_step or ft_step < inc_ft_step) minus length penalty!
    const int best_ft_step = lifted[best_idx].ft_step;
    const int best_half_step = lifted[best_idx].half_step;
    for (size_t i = 0; i < lifted.size(); ++i) {
        if (i == best_idx) continue;
        if (lifted[i].half_step < best_half_step || lifted[i].ft_step < best_ft_step) {
            lifted[i].is_prefix_adv = true;
        }
    }

    std::vector<size_t> selected_ids;
    selected_ids.push_back(best_idx);
    std::vector<uint8_t> chosen(lifted.size(), 0);
    chosen[best_idx] = 1;

    std::unordered_set<uint64_t> union_vals = lifted[best_idx].val_set;
    const int best_prog_len = lifted[best_idx].prog_len;

    while (static_cast<int>(selected_ids.size()) < max_programs && selected_ids.size() < lifted.size()) {
        int pick = -1;
        double best_sc = -1e18;
        for (size_t i = 0; i < lifted.size(); ++i) {
            if (chosen[i]) continue;
            int novel = 0;
            for (uint64_t v : lifted[i].val_set) {
                if (union_vals.find(v) == union_vals.end()) ++novel;
            }
            const bool p_adv = (novel > 0 && lifted[i].is_prefix_adv);
            const double bonus = p_adv ? (0.35 * static_cast<double>(std::max<size_t>(1, lifted[i].val_set.size()))) : 0.0;
            const double len_pen = (p_adv ? 0.05 : 0.15) * static_cast<double>(std::max(0, lifted[i].prog_len - best_prog_len));
            double sc = static_cast<double>(novel) + bonus - len_pen;
            if (sc > best_sc + 1e-9 ||
                (std::abs(sc - best_sc) <= 1e-9 && pick >= 0 && lifted[i].prog_len < lifted[pick].prog_len)) {
                best_sc = sc;
                pick = static_cast<int>(i);
            }
        }
        if (pick < 0) break;
        chosen[pick] = 1;
        selected_ids.push_back(static_cast<size_t>(pick));
        for (uint64_t v : lifted[pick].val_set) union_vals.insert(v);
    }
    res.num_selected_programs = static_cast<int>(selected_ids.size());

    // Compute value frequency across all valid lifted programs (for ranking)
    std::unordered_map<uint64_t, int> global_val_freq;
    global_val_freq.reserve(union_vals.size() * 2 + 16);
    for (const auto& lp : lifted) {
        for (uint64_t v : lp.val_set) global_val_freq[v] += 1;
    }

    // Step 4: Build union node set U (<= max_nodes), ALWAYS keeping 100% of S, T, and P_best!
    const size_t n_sv = p.starting_values.size();
    std::vector<uint64_t> nodes;
    nodes.reserve(static_cast<size_t>(max_nodes));
    FastValMap val_map;
    val_map.clear();

    auto add_node = [&](uint64_t v) -> int {
        int32_t ex = val_map.find(v);
        if (ex >= 0) return ex;
        int nid = static_cast<int>(nodes.size());
        nodes.push_back(v);
        val_map.insert(v, nid);
        return nid;
    };

    // 4a. Unique starting values S -> indices 0 .. n_s - 1
    for (i64 sv : p.starting_values) {
        add_node(static_cast<uint64_t>(sv));
    }
    const int n_s = static_cast<int>(nodes.size());
    res.num_start_unique = n_s;

    // 4b. 100% of P_best's nodes (guaranteed <= max_nodes for all competition puzzles;
    //     if P_best ever exceeded max_nodes, we expand cap to fit P_best safely!)
    const LiftedProg& best_lp = lifted[best_idx];
    for (size_t i = n_sv; i < best_lp.dag.size(); ++i) {
        add_node(best_lp.dag[i].val);
    }
    const int eff_max_nodes = std::max(max_nodes, static_cast<int>(nodes.size()));

    // Ensure all targets are present
    std::unordered_set<uint64_t> target_set;
    for (i64 t : p.targets) {
        target_set.insert(static_cast<uint64_t>(t));
        add_node(static_cast<uint64_t>(t));
    }

    // 4c. Add other selected programs via ancestor-closed priority insertion
    //     Reserve a slice (up to 96 nodes) for fast 2-op bridge nodes when multiple basins exist.
    const int bridge_reserve =
        (selected_ids.size() >= 2 && max_cross_per_node > 0 && eff_max_nodes >= 200)
            ? std::min(96, std::max(0, (eff_max_nodes - static_cast<int>(nodes.size())) / 7))
            : 0;
    const int base_node_cap = std::max(static_cast<int>(nodes.size()), eff_max_nodes - bridge_reserve);

    // Prioritize Prefix-Advantage donors right after P_best so their clean prefix nodes always fit!
    std::vector<size_t> insert_order;
    insert_order.reserve(selected_ids.size());
    for (size_t si = 1; si < selected_ids.size(); ++si) {
        if (lifted[selected_ids[si]].is_prefix_adv) insert_order.push_back(selected_ids[si]);
    }
    for (size_t si = 1; si < selected_ids.size(); ++si) {
        if (!lifted[selected_ids[si]].is_prefix_adv) insert_order.push_back(selected_ids[si]);
    }

    for (size_t lid : insert_order) {
        if (static_cast<int>(nodes.size()) >= base_node_cap) break;
        const LiftedProg& lp = lifted[lid];

        // Count how many new values this whole program brings
        int new_cnt = 0;
        for (size_t i = n_sv; i < lp.dag.size(); ++i) {
            if (val_map.find(lp.dag[i].val) < 0) ++new_cnt;
        }
        if (static_cast<int>(nodes.size()) + new_cnt <= base_node_cap) {
            for (size_t i = n_sv; i < lp.dag.size(); ++i) {
                add_node(lp.dag[i].val);
            }
            continue;
        }

        // Partial budget: prioritize targets, high-frequency nodes, then lower depth,
        // adding complete ancestor closures so every included node stays producible!
        std::vector<int> cand_nodes;
        cand_nodes.reserve(lp.dag.size() - n_sv);
        for (size_t i = n_sv; i < lp.dag.size(); ++i) {
            if (val_map.find(lp.dag[i].val) < 0) {
                cand_nodes.push_back(static_cast<int>(i));
            }
        }
        std::sort(cand_nodes.begin(), cand_nodes.end(), [&](int a, int b) {
            bool ta = (target_set.find(lp.dag[a].val) != target_set.end());
            bool tb = (target_set.find(lp.dag[b].val) != target_set.end());
            if (ta != tb) return ta > tb;
            int fa = global_val_freq[lp.dag[a].val];
            int fb = global_val_freq[lp.dag[b].val];
            if (fa != fb) return fa > fb;
            if (lp.depth[a] != lp.depth[b]) return lp.depth[a] < lp.depth[b];
            return a < b;
        });

        std::vector<int> closure;
        std::vector<uint8_t> in_cl(lp.dag.size(), 0);
        for (int idx : cand_nodes) {
            if (val_map.find(lp.dag[idx].val) >= 0) continue;
            closure.clear();
            std::vector<int> stk = {idx};
            while (!stk.empty()) {
                int u = stk.back();
                stk.pop_back();
                if (u < static_cast<int>(n_sv) || in_cl[u]) continue;
                if (val_map.find(lp.dag[u].val) >= 0) continue;
                in_cl[u] = 1;
                closure.push_back(u);
                stk.push_back(lp.dag[u].p1);
                if (lp.dag[u].p2 != lp.dag[u].p1) stk.push_back(lp.dag[u].p2);
            }
            for (int u : closure) in_cl[u] = 0;
            if (static_cast<int>(nodes.size()) + static_cast<int>(closure.size()) <= base_node_cap) {
                std::sort(closure.begin(), closure.end());
                for (int u : closure) add_node(lp.dag[u].val);
            }
            if (static_cast<int>(nodes.size()) >= base_node_cap) break;
        }
    }

    const int N = static_cast<int>(nodes.size());
    std::vector<uint8_t> is_target(N, 0);
    std::vector<uint8_t> in_best(N, 0);
    std::vector<uint8_t> in_prefix_adv(N, 0);
    std::vector<int> node_freq(N, 0);
    for (int i = 0; i < N; ++i) {
        if (target_set.find(nodes[i]) != target_set.end()) is_target[i] = 1;
        auto it = global_val_freq.find(nodes[i]);
        node_freq[i] = (it != global_val_freq.end()) ? it->second : 1;
    }
    for (size_t i = 0; i < best_lp.dag.size(); ++i) {
        int nid = val_map.find(best_lp.dag[i].val);
        if (nid >= 0) in_best[nid] = 1;
    }
    for (size_t si = 1; si < selected_ids.size(); ++si) {
        const LiftedProg& lp = lifted[selected_ids[si]];
        if (!lp.is_prefix_adv) continue;
        for (size_t i = n_sv; i < lp.dag.size(); ++i) {
            int nid = val_map.find(lp.dag[i].val);
            if (nid >= n_s && !in_best[nid]) in_prefix_adv[nid] = 1;
        }
    }

    // Step 5: Collect ALL original recipes from ALL valid lifted programs whose endpoints lie in U
    std::unordered_map<u64, size_t> recipe_map;
    recipe_map.reserve(static_cast<size_t>(max_recipes) * 2 + 256);
    std::vector<RecipeEntry> orig_recipes;
    orig_recipes.reserve(2048);

    // Record P_best's exact recipes first (guaranteed to be in U)
    std::vector<u64> best_recipe_keys;
    best_recipe_keys.reserve(best_lp.dag.size());
    for (size_t i = n_sv; i < best_lp.dag.size(); ++i) {
        int a = val_map.find(best_lp.dag[best_lp.dag[i].p1].val);
        int b = val_map.find(best_lp.dag[best_lp.dag[i].p2].val);
        int c = val_map.find(best_lp.dag[i].val);
        if (a < 0 || b < 0 || c < n_s || a == c || b == c) continue;
        uint8_t op = best_lp.dag[i].op;
        if ((op == OP_ADD || op == OP_MUL) && a > b) std::swap(a, b);
        u64 rk = pack_recipe_key(static_cast<uint16_t>(a), static_cast<uint16_t>(b), op, static_cast<uint16_t>(c));
        best_recipe_keys.push_back(rk);
        auto it = recipe_map.find(rk);
        if (it == recipe_map.end()) {
            recipe_map[rk] = orig_recipes.size();
            RecipeEntry re;
            re.a = static_cast<uint16_t>(a);
            re.b = static_cast<uint16_t>(b);
            re.op = op;
            re.out = static_cast<uint16_t>(c);
            re.is_best = true;
            re.is_orig = true;
            re.orig_freq = 1;
            orig_recipes.push_back(re);
        } else {
            orig_recipes[it->second].is_best = true;
        }
    }

    // Add original recipes from all other valid lifted programs
    for (size_t li = 0; li < lifted.size(); ++li) {
        if (li == best_idx) continue;
        const LiftedProg& lp = lifted[li];
        for (size_t i = n_sv; i < lp.dag.size(); ++i) {
            int a = val_map.find(lp.dag[lp.dag[i].p1].val);
            int b = val_map.find(lp.dag[lp.dag[i].p2].val);
            int c = val_map.find(lp.dag[i].val);
            if (a < 0 || b < 0 || c < n_s || a == c || b == c) continue;
            uint8_t op = lp.dag[i].op;
            if ((op == OP_ADD || op == OP_MUL) && a > b) std::swap(a, b);
            u64 rk = pack_recipe_key(static_cast<uint16_t>(a), static_cast<uint16_t>(b), op, static_cast<uint16_t>(c));
            auto it = recipe_map.find(rk);
            if (it == recipe_map.end()) {
                recipe_map[rk] = orig_recipes.size();
                RecipeEntry re;
                re.a = static_cast<uint16_t>(a);
                re.b = static_cast<uint16_t>(b);
                re.op = op;
                re.out = static_cast<uint16_t>(c);
                re.is_best = false;
                re.is_orig = true;
                re.orig_freq = 1;
                orig_recipes.push_back(re);
            } else {
                orig_recipes[it->second].orig_freq += 1;
            }
        }
    }

    // Compute exact min_depth[u] via Bellman-Ford / relaxation over original recipes
    std::vector<int> min_depth(N, INF_INT);
    for (int i = 0; i < n_s; ++i) min_depth[i] = 0;
    for (int iter = 0; iter < N; ++iter) {
        bool changed = false;
        for (const auto& re : orig_recipes) {
            if (min_depth[re.a] < INF_INT && min_depth[re.b] < INF_INT) {
                int nd = 1 + std::max(min_depth[re.a], min_depth[re.b]);
                if (nd < min_depth[re.out]) {
                    min_depth[re.out] = nd;
                    changed = true;
                }
            }
        }
        if (!changed) break;
    }
    for (int i = n_s; i < N; ++i) {
        if (min_depth[i] >= INF_INT) min_depth[i] = 50;
    }

    // Step 6: Discover cross-solution 1-op recipes (a op b = c) for all a, b in U
    std::vector<std::vector<RecipeEntry>> cross_by_out(N);
    const i128 vl128 = static_cast<i128>(p.value_limit);

    auto score_cross = [&](int a, int b, int c) -> double {
        int da = min_depth[a];
        int db = min_depth[b];
        int dc = min_depth[c];
        double sc = 0.0;
        if (is_target[c]) sc += 500.0;
        if (da < dc && db < dc) sc += 120.0;
        else if (std::max(da, db) <= dc) sc += 40.0;
        sc += static_cast<double>(node_freq[a] + node_freq[b]) * 18.0;
        sc += static_cast<double>(in_best[a] + in_best[b]) * 35.0;
        sc += static_cast<double>(node_freq[c]) * 8.0;
        sc -= static_cast<double>(da + db) * 6.0;
        return sc;
    };

    auto try_add_cross = [&](int a, int b, uint8_t op, uint64_t val) {
        int32_t c = val_map.find(val);
        if (c < n_s || c == a || c == b) return;
        if ((op == OP_ADD || op == OP_MUL) && a > b) std::swap(a, b);
        u64 rk = pack_recipe_key(static_cast<uint16_t>(a), static_cast<uint16_t>(b), op, static_cast<uint16_t>(c));
        if (recipe_map.find(rk) != recipe_map.end()) return;
        recipe_map[rk] = static_cast<size_t>(-1);  // Mark seen to avoid duplicates
        RecipeEntry re;
        re.a = static_cast<uint16_t>(a);
        re.b = static_cast<uint16_t>(b);
        re.op = op;
        re.out = static_cast<uint16_t>(c);
        re.is_best = false;
        re.is_orig = false;
        re.orig_freq = 0;
        re.score = score_cross(a, b, c);
        cross_by_out[c].push_back(re);
    };

    if (max_cross_per_node > 0) {
        for (int i = 0; i < N; ++i) {
            const uint64_t vi = nodes[i];
            // Diagonal i == j: vi + vi, vi * vi, vi / vi (= 1)
            {
                i128 s2 = static_cast<i128>(vi) + static_cast<i128>(vi);
                if (s2 >= 1 && s2 <= vl128) try_add_cross(i, i, OP_ADD, static_cast<uint64_t>(s2));
                i128 m2 = static_cast<i128>(vi) * static_cast<i128>(vi);
                if (m2 >= 1 && m2 <= vl128) try_add_cross(i, i, OP_MUL, static_cast<uint64_t>(m2));
                if (vi > 1 && vl128 >= 1) try_add_cross(i, i, OP_DIV, 1ULL);
            }
            for (int j = i + 1; j < N; ++j) {
                const uint64_t vj = nodes[j];
                // Addition
                i128 sum = static_cast<i128>(vi) + static_cast<i128>(vj);
                if (sum >= 1 && sum <= vl128) {
                    try_add_cross(i, j, OP_ADD, static_cast<uint64_t>(sum));
                }
                // Multiplication
                i128 prod = static_cast<i128>(vi) * static_cast<i128>(vj);
                if (prod >= 1 && prod <= vl128) {
                    try_add_cross(i, j, OP_MUL, static_cast<uint64_t>(prod));
                }
                // Subtraction & Exact Division (larger op smaller)
                if (vi > vj) {
                    uint64_t diff = vi - vj;
                    if (diff >= 1 && static_cast<i128>(diff) <= vl128) {
                        try_add_cross(i, j, OP_SUB, diff);
                    }
                    if (vj > 0 && (vi % vj) == 0) {
                        uint64_t q = vi / vj;
                        if (q >= 1 && static_cast<i128>(q) <= vl128) {
                            try_add_cross(i, j, OP_DIV, q);
                        }
                    }
                } else if (vj > vi) {
                    uint64_t diff = vj - vi;
                    if (diff >= 1 && static_cast<i128>(diff) <= vl128) {
                        try_add_cross(j, i, OP_SUB, diff);
                    }
                    if (vi > 0 && (vj % vi) == 0) {
                        uint64_t q = vj / vi;
                        if (q >= 1 && static_cast<i128>(q) <= vl128) {
                            try_add_cross(j, i, OP_DIV, q);
                        }
                    }
                }
            }
        }
    }

    // Step 6B: Fast 2-Op Bridge Recipe Synthesis ((u op1 v) op2 z = target_or_hub)
    //          Strictly bounded (<= 96 bridge nodes), prioritizing bridges that connect
    //          Prefix-Advantage archive basin nodes to target cones of the incumbent!
    std::vector<RecipeEntry> bridge_recipes;
    const int bridge_slots = std::min(96, std::max(0, eff_max_nodes - static_cast<int>(nodes.size())));
    if (max_cross_per_node > 0 && selected_ids.size() >= 2 && bridge_slots > 0) {
        // Compute fanout of each node in P_best to identify high-fanout incumbent hubs
        std::vector<int> best_fanout(N, 0);
        for (const auto& re : orig_recipes) {
            if (!re.is_best) continue;
            ++best_fanout[re.a];
            if (re.b != re.a) ++best_fanout[re.b];
        }

        // Select up to 80 targets & high-fanout hubs W (prioritizing incumbent target cones)
        std::vector<int> w_nodes;
        w_nodes.reserve(80);
        {
            std::vector<std::pair<double, int>> w_cands;
            for (int w = n_s; w < N; ++w) {
                if (!is_target[w] && best_fanout[w] < 2) continue;
                double sc = (is_target[w] ? 500.0 : 0.0) +
                            static_cast<double>(best_fanout[w]) * 45.0 +
                            static_cast<double>(in_best[w]) * 45.0 -
                            static_cast<double>(cross_by_out[w].size()) * 12.0;
                w_cands.push_back({sc, w});
            }
            std::sort(w_cands.begin(), w_cands.end(), [](const auto& x, const auto& y) {
                return (x.first != y.first) ? (x.first > y.first) : (x.second < y.second);
            });
            for (size_t i = 0; i < std::min<size_t>(w_cands.size(), 80); ++i) w_nodes.push_back(w_cands[i].second);
        }

        // Select up to 104 A_pool nodes (starting values + Prefix-Advantage basin nodes + low-depth cross-basin nodes)
        std::vector<int> a_pool;
        a_pool.reserve(104);
        {
            std::vector<uint8_t> in_ap(N, 0);
            for (int s = 0; s < n_s && static_cast<int>(a_pool.size()) < 104; ++s) {
                in_ap[s] = 1; a_pool.push_back(s);
            }
            std::vector<std::pair<double, int>> ac;
            for (int u = n_s; u < N; ++u) {
                double sc = (in_prefix_adv[u] ? 160.0 : (!in_best[u] ? 90.0 : 25.0)) +
                            static_cast<double>(node_freq[u]) * 12.0 -
                            static_cast<double>(min_depth[u]) * 7.0;
                ac.push_back({sc, u});
            }
            std::sort(ac.begin(), ac.end(), [](const auto& x, const auto& y) {
                return (x.first != y.first) ? (x.first > y.first) : (x.second < y.second);
            });
            for (const auto& [sc, u] : ac) {
                if (static_cast<int>(a_pool.size()) >= 104) break;
                if (!in_ap[u]) { in_ap[u] = 1; a_pool.push_back(u); }
            }
        }

        // Select up to 160 Z_pool partner nodes (starting values + Prefix-Advantage + high-freq hubs)
        std::vector<int> z_pool;
        z_pool.reserve(160);
        {
            std::vector<uint8_t> in_zp(N, 0);
            for (int s = 0; s < n_s && static_cast<int>(z_pool.size()) < 160; ++s) {
                in_zp[s] = 1; z_pool.push_back(s);
            }
            std::vector<std::pair<double, int>> zc;
            for (int u = n_s; u < N; ++u) {
                double sc = static_cast<double>(node_freq[u]) * 18.0 +
                            static_cast<double>(best_fanout[u]) * 14.0 +
                            (in_prefix_adv[u] ? 95.0 : (!in_best[u] ? 35.0 : 20.0)) -
                            static_cast<double>(min_depth[u]) * 3.0;
                zc.push_back({sc, u});
            }
            std::sort(zc.begin(), zc.end(), [](const auto& x, const auto& y) {
                return (x.first != y.first) ? (x.first > y.first) : (x.second < y.second);
            });
            for (const auto& [sc, u] : zc) {
                if (static_cast<int>(z_pool.size()) >= 160) break;
                if (!in_zp[u]) { in_zp[u] = 1; z_pool.push_back(u); }
            }
        }

        // Build compact hash table of intermediate bridge values m = u op1 v (m not in U)
        struct MidInfo {
            uint64_t val = 0;
            uint16_t u = 0, v = 0;
            uint8_t op1 = 0;
            uint8_t cross_flag = 0;
            uint8_t p_adv_flag = 0;
            int depth = INF_INT;
        };
        constexpr size_t MID_CAP = 131072;
        constexpr size_t MID_MASK = MID_CAP - 1;
        std::vector<MidInfo> mid_tab(MID_CAP);
        size_t mid_count = 0;

        auto insert_mid = [&](uint64_t mv, int u, int v, uint8_t op1) {
            if (mid_count >= 38000) return;
            if (val_map.find(mv) >= 0) return;
            if ((op1 == OP_ADD || op1 == OP_MUL) && u > v) std::swap(u, v);
            int d = 1 + std::max(min_depth[u], min_depth[v]);
            uint8_t cf = ((!in_best[u] || !in_best[v]) ? 1 : 0);
            uint8_t paf = ((in_prefix_adv[u] || in_prefix_adv[v]) ? 1 : 0);
            size_t idx = static_cast<size_t>(splitmix64(mv)) & MID_MASK;
            while (mid_tab[idx].val != 0) {
                if (mid_tab[idx].val == mv) {
                    if (paf > mid_tab[idx].p_adv_flag ||
                        (paf == mid_tab[idx].p_adv_flag && cf > mid_tab[idx].cross_flag) ||
                        (paf == mid_tab[idx].p_adv_flag && cf == mid_tab[idx].cross_flag && d < mid_tab[idx].depth)) {
                        mid_tab[idx].u = static_cast<uint16_t>(u);
                        mid_tab[idx].v = static_cast<uint16_t>(v);
                        mid_tab[idx].op1 = op1;
                        mid_tab[idx].cross_flag = cf;
                        mid_tab[idx].p_adv_flag = paf;
                        mid_tab[idx].depth = d;
                    }
                    return;
                }
                idx = (idx + 1) & MID_MASK;
            }
            mid_tab[idx] = MidInfo{mv, static_cast<uint16_t>(u), static_cast<uint16_t>(v), op1, cf, paf, d};
            ++mid_count;
        };

        auto find_mid = [&](uint64_t mv) -> const MidInfo* {
            if (mv == 0) return nullptr;
            size_t idx = static_cast<size_t>(splitmix64(mv)) & MID_MASK;
            while (mid_tab[idx].val != 0) {
                if (mid_tab[idx].val == mv) return &mid_tab[idx];
                idx = (idx + 1) & MID_MASK;
            }
            return nullptr;
        };

        for (size_t i = 0; i < a_pool.size() && mid_count < 38000; ++i) {
            int ui = a_pool[i];
            uint64_t vu = nodes[ui];
            i128 s2 = static_cast<i128>(vu) + static_cast<i128>(vu);
            if (s2 >= 1 && s2 <= vl128) insert_mid(static_cast<uint64_t>(s2), ui, ui, OP_ADD);
            i128 m2 = static_cast<i128>(vu) * static_cast<i128>(vu);
            if (m2 >= 1 && m2 <= vl128) insert_mid(static_cast<uint64_t>(m2), ui, ui, OP_MUL);
            for (size_t j = i + 1; j < a_pool.size() && mid_count < 38000; ++j) {
                int vj = a_pool[j];
                uint64_t vv = nodes[vj];
                i128 sum = static_cast<i128>(vu) + static_cast<i128>(vv);
                if (sum >= 1 && sum <= vl128) insert_mid(static_cast<uint64_t>(sum), ui, vj, OP_ADD);
                i128 prod = static_cast<i128>(vu) * static_cast<i128>(vv);
                if (prod >= 1 && prod <= vl128) insert_mid(static_cast<uint64_t>(prod), ui, vj, OP_MUL);
                if (vu > vv) {
                    uint64_t df = vu - vv;
                    if (df >= 1 && static_cast<i128>(df) <= vl128) insert_mid(df, ui, vj, OP_SUB);
                    if (vv > 0 && (vu % vv) == 0) insert_mid(vu / vv, ui, vj, OP_DIV);
                } else if (vv > vu) {
                    uint64_t df = vv - vu;
                    if (df >= 1 && static_cast<i128>(df) <= vl128) insert_mid(df, vj, ui, OP_SUB);
                    if (vu > 0 && (vv % vu) == 0) insert_mid(vv / vu, vj, ui, OP_DIV);
                }
            }
        }

        // Probe inverse equations (m op2 z = w) for w in W, z in Z_pool
        struct BridgeHit {
            uint16_t z = 0;
            uint16_t w = 0;
            uint8_t op2 = 0;
            bool m_is_lhs = true;
            double hit_score = 0.0;
        };
        struct BridgeCand {
            MidInfo mi;
            std::vector<BridgeHit> hits;
            double total_score = 0.0;
        };
        std::unordered_map<uint64_t, size_t> cand_idx_map;
        std::vector<BridgeCand> bridge_cands;

        auto probe_m = [&](uint64_t mv, int w, int z, uint8_t op2, bool m_is_lhs) {
            const MidInfo* mp = find_mid(mv);
            if (!mp) return;
            if (mp->u == w || mp->v == w) return;
            // Verify both steps exactly
            i64 chk1 = 0, chk2 = 0;
            if (!eval_op_safe(mp->op1, static_cast<i64>(nodes[mp->u]),
                              static_cast<i64>(nodes[mp->v]), p.value_limit, chk1) ||
                static_cast<uint64_t>(chk1) != mv) return;
            i64 lhs_v = m_is_lhs ? chk1 : static_cast<i64>(nodes[z]);
            i64 rhs_v = m_is_lhs ? static_cast<i64>(nodes[z]) : chk1;
            if (!eval_op_safe(op2, lhs_v, rhs_v, p.value_limit, chk2) ||
                static_cast<uint64_t>(chk2) != nodes[w]) return;

            bool cross_basin = (mp->cross_flag != 0 || !in_best[z] || !in_best[w]) &&
                               (in_best[w] || in_best[z] || mp->cross_flag != 0);
            bool prefix_adv_link = (mp->p_adv_flag != 0 || in_prefix_adv[z]) &&
                                   (in_best[w] || is_target[w]);
            int d_est = 1 + std::max(mp->depth, min_depth[z]);
            if (!cross_basin && !prefix_adv_link && d_est >= min_depth[w]) return;

            double hs = (is_target[w] ? 180.0 : 80.0) +
                        static_cast<double>(best_fanout[w]) * 18.0 +
                        (cross_basin ? 120.0 : 0.0) +
                        (prefix_adv_link ? 220.0 : 0.0) +
                        static_cast<double>(std::max(0, min_depth[w] - d_est)) * 35.0;

            auto it = cand_idx_map.find(mv);
            size_t bci = 0;
            if (it == cand_idx_map.end()) {
                if (bridge_cands.size() >= 1536) return;
                bci = bridge_cands.size();
                cand_idx_map[mv] = bci;
                bridge_cands.push_back(BridgeCand{*mp, {}, 0.0});
            } else {
                bci = it->second;
            }
            auto& bc = bridge_cands[bci];
            for (const auto& ex : bc.hits) {
                if (ex.w == w) return;  // Keep best 1 bridge edge per (m, w)
            }
            if (bc.hits.size() < 6) {
                bc.hits.push_back(BridgeHit{static_cast<uint16_t>(z), static_cast<uint16_t>(w), op2, m_is_lhs, hs});
                bc.total_score += hs + (bc.hits.size() >= 2 ? 220.0 : 0.0);
            }
        };

        for (int w : w_nodes) {
            const uint64_t vw = nodes[w];
            for (int z : z_pool) {
                if (z == w) continue;
                const uint64_t vz = nodes[z];
                // 1. m + z = w -> m = w - z
                if (vw > vz) probe_m(vw - vz, w, z, OP_ADD, true);
                // 2. m - z = w -> m = w + z
                {
                    i128 s = static_cast<i128>(vw) + static_cast<i128>(vz);
                    if (s >= 1 && s <= vl128) probe_m(static_cast<uint64_t>(s), w, z, OP_SUB, true);
                }
                // 3. z - m = w -> m = z - w
                if (vz > vw) probe_m(vz - vw, w, z, OP_SUB, false);
                // 4. m * z = w -> m = w / z
                if (vz > 0 && (vw % vz) == 0) probe_m(vw / vz, w, z, OP_MUL, true);
                // 5. m / z = w -> m = w * z
                {
                    i128 pr = static_cast<i128>(vw) * static_cast<i128>(vz);
                    if (pr >= 1 && pr <= vl128) probe_m(static_cast<uint64_t>(pr), w, z, OP_DIV, true);
                }
                // 6. z / m = w -> m = z / w
                if (vw > 0 && (vz % vw) == 0) probe_m(vz / vw, w, z, OP_DIV, false);
            }
        }

        if (!bridge_cands.empty()) {
            std::sort(bridge_cands.begin(), bridge_cands.end(), [](const BridgeCand& a, const BridgeCand& b) {
                if (a.total_score != b.total_score) return a.total_score > b.total_score;
                return a.mi.val < b.mi.val;
            });
            const size_t take_b = std::min<size_t>(bridge_cands.size(), static_cast<size_t>(bridge_slots));
            for (size_t bi = 0; bi < take_b; ++bi) {
                const auto& bc = bridge_cands[bi];
                if (val_map.find(bc.mi.val) >= 0) continue;
                int m_id = add_node(bc.mi.val);
                is_target.push_back(0);
                in_best.push_back(0);
                node_freq.push_back(1);
                min_depth.push_back(bc.mi.depth);
                cross_by_out.emplace_back();
                ++res.num_bridge_nodes;

                // Producer recipe: u op1 v = m_id
                RecipeEntry prod_re;
                prod_re.a = bc.mi.u;
                prod_re.b = bc.mi.v;
                prod_re.op = bc.mi.op1;
                prod_re.out = static_cast<uint16_t>(m_id);
                prod_re.is_best = false;
                prod_re.is_orig = false;
                prod_re.score = 10000.0 + bc.total_score;
                bridge_recipes.push_back(prod_re);

                // Consumer recipes: (m_id op2 z) = w or (z op2 m_id) = w
                for (const auto& h : bc.hits) {
                    uint16_t ra = h.m_is_lhs ? static_cast<uint16_t>(m_id) : h.z;
                    uint16_t rb = h.m_is_lhs ? h.z : static_cast<uint16_t>(m_id);
                    if ((h.op2 == OP_ADD || h.op2 == OP_MUL) && ra > rb) std::swap(ra, rb);
                    RecipeEntry cons_re;
                    cons_re.a = ra;
                    cons_re.b = rb;
                    cons_re.op = h.op2;
                    cons_re.out = h.w;
                    cons_re.is_best = false;
                    cons_re.is_orig = false;
                    cons_re.score = 5000.0 + h.hit_score;
                    bridge_recipes.push_back(cons_re);
                }
            }
        }
    }
    const int N_final = static_cast<int>(nodes.size());

    // Step 7: Prune recipes to <= max_recipes while ALWAYS keeping 100% of P_best's recipes
    std::vector<RecipeEntry> kept_orig;
    if (static_cast<int>(orig_recipes.size()) <= max_recipes) {
        kept_orig = std::move(orig_recipes);
    } else {
        // Keep 100% of P_best + at least 1 lowest-depth recipe per node + highest freq orig recipes
        std::vector<uint8_t> take(orig_recipes.size(), 0);
        std::vector<int> best_for_node(N_final, -1);
        int taken_cnt = 0;
        for (size_t idx = 0; idx < orig_recipes.size(); ++idx) {
            if (orig_recipes[idx].is_best) {
                take[idx] = 1;
                ++taken_cnt;
                best_for_node[orig_recipes[idx].out] = static_cast<int>(idx);
            } else {
                int out = orig_recipes[idx].out;
                int cur = best_for_node[out];
                if (cur < 0) {
                    best_for_node[out] = static_cast<int>(idx);
                } else if (!orig_recipes[cur].is_best) {
                    int d_new = std::max(min_depth[orig_recipes[idx].a], min_depth[orig_recipes[idx].b]);
                    int d_cur = std::max(min_depth[orig_recipes[cur].a], min_depth[orig_recipes[cur].b]);
                    if (d_new < d_cur) best_for_node[out] = static_cast<int>(idx);
                }
            }
        }
        for (int v = n_s; v < N_final; ++v) {
            if (best_for_node[v] >= 0 && !take[best_for_node[v]]) {
                take[best_for_node[v]] = 1;
                ++taken_cnt;
            }
        }
        std::vector<size_t> rem_orig;
        for (size_t idx = 0; idx < orig_recipes.size(); ++idx) {
            if (!take[idx]) rem_orig.push_back(idx);
        }
        std::sort(rem_orig.begin(), rem_orig.end(), [&](size_t x, size_t y) {
            if (orig_recipes[x].orig_freq != orig_recipes[y].orig_freq) {
                return orig_recipes[x].orig_freq > orig_recipes[y].orig_freq;
            }
            int dx = min_depth[orig_recipes[x].a] + min_depth[orig_recipes[x].b];
            int dy = min_depth[orig_recipes[y].a] + min_depth[orig_recipes[y].b];
            return dx < dy;
        });
        for (size_t idx : rem_orig) {
            if (taken_cnt >= max_recipes) break;
            take[idx] = 1;
            ++taken_cnt;
        }
        for (size_t idx = 0; idx < orig_recipes.size(); ++idx) {
            if (take[idx]) kept_orig.push_back(orig_recipes[idx]);
        }
    }

    // Per-node cross-recipe pruning
    std::vector<RecipeEntry> kept_cross;
    for (int v = n_s; v < N_final; ++v) {
        auto& vec = cross_by_out[v];
        if (vec.empty()) continue;
        std::sort(vec.begin(), vec.end(), [](const RecipeEntry& x, const RecipeEntry& y) {
            if (x.score != y.score) return x.score > y.score;
            if (x.a != y.a) return x.a < y.a;
            if (x.b != y.b) return x.b < y.b;
            return x.op < y.op;
        });
        int lim = is_target[v] ? std::max(max_cross_per_node, std::min(16, max_cross_per_node + 4))
                               : max_cross_per_node;
        if (static_cast<int>(vec.size()) > lim) vec.resize(static_cast<size_t>(lim));
        for (const auto& re : vec) kept_cross.push_back(re);
    }

    // Global cross + bridge recipe cap so total recipes <= max_recipes (prioritize bridge recipes!)
    int rem_budget = std::max(0, max_recipes - static_cast<int>(kept_orig.size()));
    std::vector<RecipeEntry> kept_bridge;
    if (!bridge_recipes.empty() && rem_budget > 0) {
        int b_take = std::min(rem_budget, static_cast<int>(bridge_recipes.size()));
        kept_bridge.assign(bridge_recipes.begin(), bridge_recipes.begin() + b_take);
        rem_budget -= b_take;
    }
    if (static_cast<int>(kept_cross.size()) > rem_budget) {
        std::sort(kept_cross.begin(), kept_cross.end(), [&](const RecipeEntry& x, const RecipeEntry& y) {
            if (is_target[x.out] != is_target[y.out]) return is_target[x.out] > is_target[y.out];
            if (x.score != y.score) return x.score > y.score;
            return x.out < y.out;
        });
        kept_cross.resize(static_cast<size_t>(rem_budget));
    }

    res.num_orig_recipes = static_cast<int>(kept_orig.size());
    res.num_bridge_recipes = static_cast<int>(kept_bridge.size());
    res.num_cross_recipes = static_cast<int>(kept_cross.size()) + res.num_bridge_recipes;

    std::vector<RecipeEntry> final_recipes;
    final_recipes.reserve(kept_orig.size() + kept_bridge.size() + kept_cross.size());
    for (const auto& re : kept_orig) final_recipes.push_back(re);
    for (const auto& re : kept_bridge) final_recipes.push_back(re);
    for (const auto& re : kept_cross) final_recipes.push_back(re);

    // Map final recipe keys -> index for incumbent hint extraction
    std::unordered_map<u64, int> final_rmap;
    final_rmap.reserve(final_recipes.size() * 2 + 16);
    for (size_t idx = 0; idx < final_recipes.size(); ++idx) {
        const auto& re = final_recipes[idx];
        final_rmap[pack_recipe_key(re.a, re.b, re.op, re.out)] = static_cast<int>(idx);
    }

    // Step 8: Extract exact incumbent hint (nodes, recipes, topological ranks)
    std::vector<int> inc_ranks(N_final, 0);
    std::vector<int> inc_node_ids;
    std::vector<int> inc_recipe_ids;
    inc_node_ids.reserve(best_lp.dag.size());
    inc_recipe_ids.reserve(best_lp.dag.size());

    for (size_t i = n_sv; i < best_lp.dag.size(); ++i) {
        int a = val_map.find(best_lp.dag[best_lp.dag[i].p1].val);
        int b = val_map.find(best_lp.dag[best_lp.dag[i].p2].val);
        int c = val_map.find(best_lp.dag[i].val);
        if (a < 0 || b < 0 || c < n_s) continue;
        uint8_t op = best_lp.dag[i].op;
        if ((op == OP_ADD || op == OP_MUL) && a > b) std::swap(a, b);
        u64 rk = pack_recipe_key(static_cast<uint16_t>(a), static_cast<uint16_t>(b), op, static_cast<uint16_t>(c));
        auto it = final_rmap.find(rk);
        if (it == final_rmap.end()) continue;
        inc_node_ids.push_back(c);
        inc_recipe_ids.push_back(it->second);
        inc_ranks[c] = 1 + std::max(inc_ranks[a], inc_ranks[b]);
    }

    std::vector<int> target_ids;
    for (int i = 0; i < N_final; ++i) {
        if (is_target[i]) target_ids.push_back(i);
    }

    res.valid = true;
    res.nodes = std::move(nodes);
    res.target_node_ids = std::move(target_ids);
    res.recipes = std::move(final_recipes);
    res.incumbent_len = best_lp.prog_len;
    res.incumbent_dag_len = static_cast<int>(inc_node_ids.size());
    res.incumbent_node_ids = std::move(inc_node_ids);
    res.incumbent_recipe_ids = std::move(inc_recipe_ids);
    res.incumbent_ranks = std::move(inc_ranks);
    res.incumbent_program = best_lp.prog;
    return res;
}

// ============================================================================
// 5. Strict JSONL Parser & Compact Serializer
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
        std::string op_str;
        i64 ri = 0, rj = 0, rd = 0;
        if (!parse_string(s, pos, op_str)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_i64(s, pos, ri)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_i64(s, pos, rj)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_i64(s, pos, rd)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != ']') return false;

        uint8_t op = 255;
        if (op_str == "+") op = OP_ADD;
        else if (op_str == "-") op = OP_SUB;
        else if (op_str == "*") op = OP_MUL;
        else if (op_str == "/") op = OP_DIV;
        if (op > 3) return false;
        out.push_back(Instr{op, static_cast<uint8_t>(ri), static_cast<uint8_t>(rj),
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

static bool parse_programs_list(const std::string& s, size_t& pos,
                                std::vector<std::vector<Instr>>& out) {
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
        std::vector<Instr> prog;
        if (!parse_program_array(s, pos, prog)) return false;
        out.push_back(std::move(prog));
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
        else if (op_str == "in" || op_str == "input" || op_str == "") op = OP_INPUT;
        else return false;

        out.push_back(DagNode{static_cast<uint64_t>(val),
                              static_cast<uint16_t>(p1),
                              static_cast<uint16_t>(p2),
                              op});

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

template <typename T>
static std::string serialize_int_vec(const std::vector<T>& v) {
    std::string out;
    out.reserve(v.size() * 8 + 2);
    out.push_back('[');
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.append(std::to_string(v[i]));
    }
    out.push_back(']');
    return out;
}

static std::string serialize_recipes_json(const std::vector<RecipeEntry>& recipes) {
    std::string out;
    out.reserve(recipes.size() * 20 + 4);
    out.push_back('[');
    char buf[48];
    for (size_t i = 0; i < recipes.size(); ++i) {
        if (i > 0) out.push_back(',');
        int n = std::snprintf(buf, sizeof(buf), "[%u,%u,\"%c\",%u]",
                              static_cast<unsigned>(recipes[i].a),
                              static_cast<unsigned>(recipes[i].b),
                              OP_CHARS[recipes[i].op],
                              static_cast<unsigned>(recipes[i].out));
        out.append(buf, static_cast<size_t>(n));
    }
    out.push_back(']');
    return out;
}

struct AugmentRequest {
    Puzzle puzzle;
    std::vector<std::vector<Instr>> programs;
    int max_nodes = -1;
    int max_recipes = -1;
    int max_programs = -1;
    int max_cross_per_node = -1;
};

static bool parse_augment_json(const std::string& line, AugmentRequest& req) {
    size_t pos = 0;
    skip_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos;
    req = AugmentRequest{};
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
            if (!parse_string(line, pos, req.puzzle.id)) return false;
        } else if (key == "starting_values") {
            if (!parse_i64_array(line, pos, req.puzzle.starting_values)) return false;
        } else if (key == "targets") {
            if (!parse_i64_array(line, pos, req.puzzle.targets)) return false;
        } else if (key == "value_limit") {
            if (!parse_i64(line, pos, req.puzzle.value_limit)) return false;
        } else if (key == "registers") {
            i64 r = 48;
            if (!parse_i64(line, pos, r)) return false;
            req.puzzle.registers = static_cast<int>(r);
        } else if (key == "programs") {
            if (!parse_programs_list(line, pos, req.programs)) return false;
        } else if (key == "max_nodes") {
            i64 v = -1;
            if (!parse_i64(line, pos, v)) return false;
            req.max_nodes = static_cast<int>(v);
        } else if (key == "max_recipes") {
            i64 v = -1;
            if (!parse_i64(line, pos, v)) return false;
            req.max_recipes = static_cast<int>(v);
        } else if (key == "max_programs") {
            i64 v = -1;
            if (!parse_i64(line, pos, v)) return false;
            req.max_programs = static_cast<int>(v);
        } else if (key == "max_cross_per_node") {
            i64 v = -1;
            if (!parse_i64(line, pos, v)) return false;
            req.max_cross_per_node = static_cast<int>(v);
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

struct ScheduleRequest {
    Puzzle puzzle;
    std::vector<DagNode> nodes;
    std::vector<i64> anchor_values;
    int trials = -1;
    i64 seed = -1;
    int max_remat_clones = -1;
};

static bool parse_schedule_json(const std::string& line, ScheduleRequest& req) {
    size_t pos = 0;
    skip_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos;
    req = ScheduleRequest{};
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
            if (!parse_string(line, pos, req.puzzle.id)) return false;
        } else if (key == "starting_values") {
            if (!parse_i64_array(line, pos, req.puzzle.starting_values)) return false;
        } else if (key == "targets") {
            if (!parse_i64_array(line, pos, req.puzzle.targets)) return false;
        } else if (key == "value_limit") {
            if (!parse_i64(line, pos, req.puzzle.value_limit)) return false;
        } else if (key == "registers") {
            i64 r = 48;
            if (!parse_i64(line, pos, r)) return false;
            req.puzzle.registers = static_cast<int>(r);
        } else if (key == "nodes" || key == "dag") {
            if (!parse_dag_nodes_array(line, pos, req.nodes)) return false;
        } else if (key == "anchor_values") {
            if (!parse_i64_array(line, pos, req.anchor_values)) return false;
        } else if (key == "trials") {
            i64 v = -1;
            if (!parse_i64(line, pos, v)) return false;
            req.trials = static_cast<int>(v);
        } else if (key == "seed") {
            if (!parse_i64(line, pos, req.seed)) return false;
        } else if (key == "max_remat_clones") {
            i64 v = 0;
            if (!parse_i64(line, pos, v)) return false;
            req.max_remat_clones = static_cast<int>(v);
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

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string mode;
    int default_max_nodes = 1800;
    int default_max_recipes = 9500;
    int default_max_programs = 32;
    int default_max_cross_per_node = 16;
    int default_trials = 128;
    int default_max_remat_clones = 0;
    u64 default_seed = 42ULL;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "augment" || arg == "schedule") && mode.empty()) {
            mode = arg;
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--max-nodes" && i + 1 < argc) {
            default_max_nodes = std::atoi(argv[++i]);
        } else if (arg == "--max-recipes" && i + 1 < argc) {
            default_max_recipes = std::atoi(argv[++i]);
        } else if (arg == "--max-programs" && i + 1 < argc) {
            default_max_programs = std::atoi(argv[++i]);
        } else if (arg == "--max-cross-per-node" && i + 1 < argc) {
            default_max_cross_per_node = std::atoi(argv[++i]);
        } else if (arg == "--trials" && i + 1 < argc) {
            default_trials = std::atoi(argv[++i]);
        } else if (arg == "--max-remat-clones" && i + 1 < argc) {
            default_max_remat_clones = std::atoi(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            default_seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        }
    }

    if (mode != "augment" && mode != "schedule") {
        std::cerr << "Usage: dag_scheduler <augment|schedule> [options]\n";
        return 2;
    }

    std::string line;
    if (mode == "augment") {
        while (std::getline(std::cin, line)) {
            size_t pos = 0;
            skip_ws(line, pos);
            if (pos >= line.size()) continue;
            AugmentRequest req;
            if (!parse_augment_json(line, req)) {
                std::cerr << "Failed to parse augment JSON line.\n";
                return 1;
            }
            int mn = (req.max_nodes > 0) ? req.max_nodes : default_max_nodes;
            int mr = (req.max_recipes > 0) ? req.max_recipes : default_max_recipes;
            int mp = (req.max_programs > 0) ? req.max_programs : default_max_programs;
            int mc = (req.max_cross_per_node >= 0) ? req.max_cross_per_node : default_max_cross_per_node;

            AugmentResult ar = augment_recipe_graph(req.puzzle, req.programs, mn, mr, mp, mc);
            std::string out;
            if (!ar.valid) {
                out = "{\"id\":\"" + escape_json_str(req.puzzle.id) +
                      "\",\"valid\":false,\"error\":\"" + escape_json_str(ar.error) + "\"}\n";
            } else {
                out.reserve(65536);
                out += "{\"id\":\"" + escape_json_str(req.puzzle.id) + "\"";
                out += ",\"valid\":true";
                out += ",\"starting_values\":" + serialize_int_vec(req.puzzle.starting_values);
                out += ",\"targets\":" + serialize_int_vec(req.puzzle.targets);
                out += ",\"value_limit\":" + std::to_string(req.puzzle.value_limit);
                out += ",\"registers\":" + std::to_string(req.puzzle.registers);
                out += ",\"num_start_unique\":" + std::to_string(ar.num_start_unique);
                out += ",\"nodes\":" + serialize_int_vec(ar.nodes);
                out += ",\"target_node_ids\":" + serialize_int_vec(ar.target_node_ids);
                out += ",\"recipes\":" + serialize_recipes_json(ar.recipes);
                out += ",\"incumbent_len\":" + std::to_string(ar.incumbent_len);
                out += ",\"incumbent_dag_len\":" + std::to_string(ar.incumbent_dag_len);
                out += ",\"incumbent_node_ids\":" + serialize_int_vec(ar.incumbent_node_ids);
                out += ",\"incumbent_recipe_ids\":" + serialize_int_vec(ar.incumbent_recipe_ids);
                out += ",\"incumbent_ranks\":" + serialize_int_vec(ar.incumbent_ranks);
                out += ",\"incumbent_program\":" + serialize_program_json(ar.incumbent_program);
                out += ",\"stats\":{\"num_input_programs\":" + std::to_string(ar.num_input_programs);
                out += ",\"num_valid_programs\":" + std::to_string(ar.num_valid_programs);
                out += ",\"num_selected_programs\":" + std::to_string(ar.num_selected_programs);
                out += ",\"num_nodes\":" + std::to_string(ar.nodes.size());
                out += ",\"num_orig_recipes\":" + std::to_string(ar.num_orig_recipes);
                out += ",\"num_cross_recipes\":" + std::to_string(ar.num_cross_recipes);
                out += ",\"num_bridge_nodes\":" + std::to_string(ar.num_bridge_nodes);
                out += ",\"num_bridge_recipes\":" + std::to_string(ar.num_bridge_recipes);
                out += ",\"num_total_recipes\":" + std::to_string(ar.recipes.size());
                out += "}}\n";
            }
            std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
            std::cout.flush();
        }
    } else {
        while (std::getline(std::cin, line)) {
            size_t pos = 0;
            skip_ws(line, pos);
            if (pos >= line.size()) continue;
            ScheduleRequest req;
            if (!parse_schedule_json(line, req)) {
                std::cerr << "Failed to parse schedule JSON line.\n";
                return 1;
            }
            int tr = (req.trials >= 0) ? req.trials : default_trials;
            u64 sd = (req.seed >= 0) ? static_cast<u64>(req.seed) : default_seed;
            int mr = (req.max_remat_clones >= 0) ? req.max_remat_clones : default_max_remat_clones;

            ScheduleResult sr = schedule_dag_to_48(req.puzzle, req.nodes, sd, tr, true, mr, req.anchor_values);
            std::string out = "{\"id\":\"" + escape_json_str(req.puzzle.id) +
                              "\",\"valid\":" + (sr.valid ? "true" : "false") +
                              ",\"instruction_count\":" + std::to_string(sr.program.size()) +
                              ",\"peak_live\":" + std::to_string(sr.peak_live) +
                              ",\"used_spill\":" + (sr.used_spill ? "true" : "false") +
                              ",\"used_fast_path\":" + (sr.used_fast_path ? "true" : "false") +
                              ",\"used_anchor\":" + (sr.used_anchor ? "true" : "false") +
                              ",\"remat_clones\":" + std::to_string(sr.remat_clones) +
                              ",\"program\":" + serialize_program_json(sr.program) + "}\n";
            std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
            std::cout.flush();
        }
    }
    return 0;
}
