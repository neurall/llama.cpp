#pragma once
// fork: how much of a model's time on the card goes into chains of kernels that could have been one: each reads what the one before it wrote, nobody else does, and no kernel for
// them exists or was used. Found by the data that flows, with no list of patterns, and weighed by measured time: every graph is timed launch by launch once, on its second call (the
// first loads kernels), and counts as often as it is called. Over the limit our runs end (LLAMA_STRICT_FORK=1). Pure; tests/test-fuse-miss-fork.cpp. The timing: ggml-cuda.cu
// GGML_CUDA_CHAIN_SHARE=N: percent, 0: off; without LLAMA_STRICT_FORK it only tells

#include "ggml.h"
#include "../ggml-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct ggml_cuda_chain_launch_fork { int first; bool alone; double us; };   // its first node, no kernel for several nodes, its time on the card

struct ggml_cuda_chain_share_fork {
    struct sum { double us = 0; int n = 0; };
    double total = 0;
    std::map<std::string, sum> chains;   // kinds of the kernels in a chain -> their time
    using no_kernel_t = std::function<const char *(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *)>;

    static int limit() {   // percent of the model's time, the user's number
        static const int v = getenv("GGML_CUDA_CHAIN_SHARE") ? atoi(getenv("GGML_CUDA_CHAIN_SHARE")) : getenv("LLAMA_STRICT_FORK") && atoi(getenv("LLAMA_STRICT_FORK")) != 0 ? 40 : 0;
        return v;
    }
    static bool heavy(const ggml_tensor * t) { return t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID; }
    static bool small(const ggml_tensor * t) {   // number by number or row by row: can ride along in the kernel before it
        switch (t->op) {
            case GGML_OP_ADD: case GGML_OP_ADD_ID: case GGML_OP_SUB: case GGML_OP_MUL: case GGML_OP_DIV: case GGML_OP_SCALE: case GGML_OP_SQR: case GGML_OP_SQRT: case GGML_OP_LOG:
            case GGML_OP_SIN: case GGML_OP_COS: case GGML_OP_CLAMP: case GGML_OP_UNARY: case GGML_OP_GLU: case GGML_OP_NORM: case GGML_OP_RMS_NORM: case GGML_OP_ROPE:
            case GGML_OP_SET_ROWS: case GGML_OP_CPY: return true;
            default: return false;
        }
    }

    ggml_cuda_chain_share_fork() = default;
    ggml_cuda_chain_share_fork(const ggml_cgraph * g, const std::vector<ggml_cuda_chain_launch_fork> & launches, const no_kernel_t & no_kernel) {
        std::unordered_map<const ggml_tensor *, int> node, at;   // node -> its index, and the launch that ran it alone
        for (int i = 0; i < g->n_nodes; i++) { node[g->nodes[i]] = i; }
        struct group { double us = 0; int n = 0, heavy = 0; std::string kinds; };
        std::vector<group> groups(launches.size());
        std::vector<int>   in(launches.size());
        const auto find = [&](int k) { while (in[k] != k) { k = in[k]; } return k; };
        // the launch whose result s is, when only one node reads it
        const auto own = [&](const ggml_tensor * s) {
            for (const ggml_tensor * t = s; t; t = t->src[0]) {
                const auto it = node.find(t);
                if (it == node.end() || ggml_node_get_use_count(g, it->second) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) { return -1; }
                if (t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE) { const auto l = at.find(t); return l == at.end() ? -1 : l->second; }
            }
            return -1;
        };
        for (int k = 0; k < (int) launches.size(); k++) {
            const ggml_tensor * t = g->nodes[launches[k].first];
            total += launches[k].us;
            in[k]  = k;
            if (!launches[k].alone || (!heavy(t) && !small(t))) { continue; }
            at[t]     = k;
            groups[k] = { launches[k].us, 1, heavy(t), ggml_op_desc(t) };
            if (!small(t)) { continue; }   // a matmul begins a chain
            int parts[2] = { t->src[0] ? own(t->src[0]) : -1, t->src[1] ? own(t->src[1]) : -1 };
            if (parts[0] < 0) { std::swap(parts[0], parts[1]); }
            if (parts[0] < 0) { continue; }
            const ggml_tensor * a = g->nodes[launches[parts[0]].first], * b = parts[1] < 0 ? nullptr : g->nodes[launches[parts[1]].first];
            const char * why = no_kernel ? no_kernel(a, b, t) : nullptr;
            if (why && strncmp(why, "by choice: ", 11) == 0) { continue; }   // the one kernel is slower or unsafe
            for (int p : parts) {
                if (p < 0 || find(p) == find(k)) { continue; }
                group & from = groups[find(p)], & to = groups[find(k)];
                if (from.heavy + to.heavy > (t->op == GGML_OP_GLU ? 2 : 1)) { continue; }   // two matmuls run side by side; only gate and up share their input
                to = { from.us + to.us, from.n + to.n, from.heavy + to.heavy, p == parts[0] ? from.kinds + "+" + to.kinds : from.kinds + "+(" + to.kinds + ")" };
                in[find(p)] = find(k);
            }
        }
        for (int k = 0; k < (int) launches.size(); k++) {
            if (in[k] == k && groups[k].n > 1) { sum & s = chains[groups[k].kinds]; s.us += groups[k].us; s.n++; }
        }
    }

    void add(const ggml_cuda_chain_share_fork & o, double calls) {
        total += o.total * calls;
        for (const auto & [what, s] : o.chains) { sum & t = chains[what]; t.us += s.us * calls; t.n += (int) (s.n * calls); }
    }
    double share() const {   // of the chains that repeat
        double us = 0;
        for (const auto & [what, s] : chains) { us += s.n > 1 ? s.us : 0; }
        return total > 0 ? 100 * us / total : 0;
    }
    std::string line(int device, const char * pass) const {
        std::vector<std::pair<double, std::string>> v;
        for (const auto & [what, s] : chains) { if (s.n > 1) { v.push_back({ s.us, what }); } }
        std::sort(v.rbegin(), v.rend());
        char b[160];
        snprintf(b, sizeof b, "UNFUSED CHAINS: CUDA%d, %s: %.1f %% of the time in kernels that could have been one:", device, pass, share());
        std::string r = b;
        for (size_t i = 0; i < v.size() && i < 5; i++) { snprintf(b, sizeof b, "%s %.1f %% ", i ? "," : "", 100 * v[i].first / total); r += b + v[i].second; }
        return r;
    }
};

// all graphs of a card: which call is timed, and the sum over what was
struct ggml_cuda_chain_book_fork {
    struct graph { int64_t calls = 0; int nodes = 0; bool timed = false, few = false; ggml_cuda_chain_share_fork share; };
    std::mutex mutex;
    std::map<std::pair<int, int64_t>, graph> graphs;
    int64_t calls = 0;

    static ggml_cuda_chain_book_fork & get() { static ggml_cuda_chain_book_fork b; return b; }
    static int64_t key(const ggml_cgraph * g) {
        int64_t k = g->n_nodes;
        for (int i = 0; i < g->n_nodes && i < 16; i++) { k = k * 31 + g->nodes[i]->ne[1] * 7 + (int64_t) g->nodes[i]->op; }
        return k;
    }
    bool due(int device, const ggml_cgraph * g) {   // seen before, not timed yet: this call must not be a recording
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = graphs.find({ device, key(g) });
        return it != graphs.end() && !it->second.timed;
    }
    void called(int device, const ggml_cgraph * g) {
        std::lock_guard<std::mutex> lock(mutex);
        graph & e = graphs[{ device, key(g) }];
        e.calls++;
        e.nodes = g->n_nodes;
        calls++;
    }
    void timed(int device, const ggml_cgraph * g, ggml_cuda_chain_share_fork share) {
        int64_t rows = 0;
        for (int i = 0; i < g->n_nodes; i++) { const ggml_tensor * t = g->nodes[i]; if (ggml_cuda_chain_share_fork::heavy(t)) { rows = std::max(rows, t->src[1]->ne[1] * t->src[1]->ne[2]); } }
        std::lock_guard<std::mutex> lock(mutex);
        graph & e = graphs[{ device, key(g) }];
        e.timed = true;
        e.few   = rows <= 8;   // an answer's tokens and a draft's check; longer passes are judged for themselves, one would hide the other
        e.share = std::move(share);
    }
    // enough to judge: at 8, 16, 32 ... calls, when most of the work was in graphs that were timed
    bool time_to_judge() {
        std::lock_guard<std::mutex> lock(mutex);
        if (calls < 8 || (calls & (calls - 1)) != 0) { return false; }
        int64_t all = 0, known = 0;
        for (const auto & [k, e] : graphs) { all += e.calls * e.nodes; known += e.timed ? e.calls * e.nodes : 0; }
        return 2 * known > all;
    }
    // the sum over the graphs of one kind of pass
    ggml_cuda_chain_share_fork all(int device, bool few) {
        std::lock_guard<std::mutex> lock(mutex);
        ggml_cuda_chain_share_fork r;
        for (const auto & [k, e] : graphs) { if (k.first == device && e.timed && e.few == few) { r.add(e.share, (double) e.calls); } }
        return r;
    }
};
