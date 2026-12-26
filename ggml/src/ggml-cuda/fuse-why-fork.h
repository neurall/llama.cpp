// fork, dev: GGML_CUDA_FUSE_WHY=1: what the fusers did with a graph, printed once per graph size on a device: the fused groups (their ops), the nodes that
// ran alone (op and shape), and the runs of two or more lone small ops in a row (what a fuser could still take). Any token count: a draft's verify
// call of 2 tokens shows the fusions its one-token graph has and it lost. Pure bookkeeping, no CUDA: the node loop of the graph compute feeds it.
#pragma once

#include "ggml.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

struct ggml_cuda_fuse_why_fork {
    std::map<std::string, int> fused, alone, runs;
    std::map<std::string, std::string> ctx;   // a lone kind's first node and the nodes after it, views too: op(name)/uses, for the order or shape a fuser missed
    std::string run;
    int         run_n = 0;

    static int level() {   // 2: also graphs under 64 nodes (the pieces of a pass split over the cards), the first 200 sizes
        static const int v = getenv("GGML_CUDA_FUSE_WHY") ? atoi(getenv("GGML_CUDA_FUSE_WHY")) : 0;
        return v;
    }
    static bool on() { return level() != 0; }
    static size_t most() { return level() > 1 ? 200 : 24; }
    // the graph sizes already reported (a graph of the same size on a device is the same graph): collect only for a new one, the first 24, so the log
    // can stay on in every timed run (the per-node map inserts ran on every evaluation before)
    static std::mutex & said_mtx() { static std::mutex m; return m; }
    static std::set<std::pair<int, int64_t>> & said() { static std::set<std::pair<int, int64_t>> s; return s; }
    // a graph's key: its node count and the second dims of its first 16 nodes (1- and 2-token decode graphs have the same node count, so the
    // 1-token one was never reported)
    static int64_t key(const ggml_cgraph * g) {
        int64_t k = g->n_nodes;
        for (int i = 0; i < g->n_nodes && i < 16; ++i) { k = k*31 + g->nodes[i]->ne[1]; }
        return k;
    }
    // graphs under 64 nodes (the pieces of a split prompt pass, small helper graphs) are skipped: they used up the 24 before decode ran
    static bool wanted(int device, const ggml_cgraph * g) {
        if (!on() || (g->n_nodes < 64 && level() < 2)) { return false; }
        std::lock_guard<std::mutex> lock(said_mtx());
        return said().size() < most() && !said().count({ device, key(g) });
    }
    static bool claim(int device, const ggml_cgraph * g) {
        std::lock_guard<std::mutex> lock(said_mtx());
        return said().size() < most() && said().insert({ device, key(g) }).second;
    }
    static std::string shape(const ggml_tensor * t) {
        char b[64];
        snprintf(b, sizeof b, "[%lld,%lld,%lld]", (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2] * t->ne[3]);
        return b;
    }
    static bool heavy(ggml_op op) {   // a matmul or attention ends a run of small ops
        return op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID || op == GGML_OP_FLASH_ATTN_EXT;
    }
    void end_run() {
        if (run_n >= 2) { ++runs[run]; }
        run.clear();
        run_n = 0;
    }
    // nodes first..last ran as one fused group
    void group(const ggml_cgraph * g, int first, int last) {
        end_run();
        std::string k;
        for (int i = first; i <= last; ++i) { k += std::string(i == first ? "" : "+") + ggml_op_desc(g->nodes[i]); }
        ++fused[k + " " + shape(g->nodes[last])];
    }
    // node i ran alone
    void lone(const ggml_cgraph * g, int i) {
        const ggml_tensor * t = g->nodes[i];
        const std::string kind = std::string(ggml_op_desc(t)) + (heavy(t->op) ? std::string(" ") + ggml_type_name(t->src[0]->type) : "") + " " + shape(t);
        if (++alone[kind] == 1) {
            std::string c;
            for (int k = i; k < g->n_nodes && k <= i + 7; ++k) {
                const ggml_tensor * n = g->nodes[k];
                c += std::string(k == i ? "" : " > ") + ggml_op_desc(n) + "(" + n->name + ")/" + std::to_string(ggml_node_get_use_count(g, k)) + " " + ggml_type_name(n->type);
            }
            ctx[kind] = c;
        }
        if (heavy(t->op)) {
            end_run();
            return;
        }
        run += std::string(run_n ? " " : "") + ggml_op_desc(t);
        ++run_n;
    }
    // the lines of the report, biggest counts first (top of each kind)
    std::vector<std::string> report(int top) {
        end_run();
        std::vector<std::string> out;
        const auto dump = [&](const char * what, const std::map<std::string, int> & m) {
            std::vector<std::pair<int, std::string>> v;
            int total = 0;
            for (const auto & kv : m) { v.push_back({ kv.second, kv.first }); total += kv.second; }
            std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
            out.push_back(std::string(what) + ": " + std::to_string(total) + " in " + std::to_string(m.size()) + " kinds");
            for (int i = 0; i < (int) v.size() && i < top; ++i) { out.push_back("  " + std::to_string(v[i].first) + " x " + v[i].second); }
            if (&m == &alone) {
                for (int i = 0; i < (int) v.size() && i < top; ++i) { out.push_back("  next to " + v[i].second + ": " + ctx[v[i].second]); }
            }
        };
        dump("fused groups", fused);
        dump("lone nodes", alone);
        dump("runs of lone small ops", runs);
        return out;
    }
};
