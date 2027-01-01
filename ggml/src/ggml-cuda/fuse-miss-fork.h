#pragma once
// fork: nodes that ran one by one although a kernel for all of them exists. Every pattern of fusion.cu is asked for by the data that flows through it, not by the order or the format
// its matcher wants: what stands here and was not fused is a matcher that did not recognise its sequence. Pure; tests/test-fuse-miss-fork.cpp. The log line: ggml-cuda.cu

#include "ggml.h"
#include "../ggml-impl.h"

#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

struct ggml_cuda_fuse_miss_fork {
    const ggml_cgraph * g;
    std::unordered_map<const ggml_tensor *, int> at;
    std::vector<bool> alone;
    struct miss { int n = 0; std::string first; };
    std::map<std::string, miss> found; // pattern and why -> how often

    explicit ggml_cuda_fuse_miss_fork(const ggml_cgraph * g) : g(g), alone(g->n_nodes, false) {
        for (int i = 0; i < g->n_nodes; i++) { at[g->nodes[i]] = i; }
    }

    static const ggml_tensor * through(const ggml_tensor * t) { // the node whose data a view or another shape shows
        while (t && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE)) { t = t->src[0]; }
        return t;
    }
    static bool weight(const ggml_tensor * t) { t = through(t); return t && t->op == GGML_OP_NONE && !(t->flags & GGML_TENSOR_FLAG_INPUT); }

    // src of a node that ran alone, and nobody else reads it: a kernel of both could have kept it to itself
    const ggml_tensor * own(const ggml_tensor * src) const {
        for (const ggml_tensor * t = src; t; t = t->src[0]) {
            const auto it = at.find(t);
            if (it == at.end() || ggml_node_get_use_count(g, it->second) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) { return nullptr; }
            if (t == through(t)) { return alone[it->second] ? t : nullptr; }
        }
        return nullptr;
    }
    const ggml_tensor * own(const ggml_tensor * src, ggml_op op) const { const ggml_tensor * t = own(src); return t && t->op == op ? t : nullptr; }
    const ggml_tensor * own(const ggml_tensor * src, ggml_unary_op op) const { const ggml_tensor * t = own(src, GGML_OP_UNARY); return t && ggml_get_unary_op(t) == op ? t : nullptr; }
    const ggml_tensor * own_mm(const ggml_tensor * src) const { const ggml_tensor * t = own(src); return t && (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) ? t : nullptr; }

    void say(const char * what, const ggml_tensor * t, const std::vector<const ggml_tensor *> & parts) {
        // why: another node in between, a format, else its shape or where it lies
        std::string why, first;
        int lo = at[t];
        for (const ggml_tensor * p : parts) { lo = std::min(lo, at[p]); }
        int between = 0;
        for (int i = lo; i < at[t]; i++) {
            bool part = g->nodes[i] == through(g->nodes[i]) ? false : true;
            for (const ggml_tensor * p : parts) { part = part || p == g->nodes[i]; }
            between += !part;
        }
        if (between > 0) { why = "other nodes stand between"; }
        for (const ggml_tensor * p : parts) {
            const ggml_type type = p->src[0] ? p->src[0]->type : p->type;
            if (p->type != GGML_TYPE_F32) { why += (why.empty() ? "" : ", ") + std::string("a result in ") + ggml_type_name(p->type); }
            if (p->op == GGML_OP_MUL_MAT || p->op == GGML_OP_MUL_MAT_ID) { first += std::string(" weight ") + p->src[0]->name + " " + ggml_type_name(type) + ","; }
        }
        if (why.empty()) { why = "its shape, its strides or where it lies"; }
        miss & m = found[std::string(what) + ": " + why];
        if (m.n++ == 0) {
            first += std::string(" ") + t->name + " [" + std::to_string(t->ne[0]) + "," + std::to_string(t->ne[1]) + "," + std::to_string(t->ne[2]) + "," + std::to_string(t->ne[3]) + "], nodes";
            for (int i = lo; i <= at[t] && i < lo + 12; i++) { first += std::string(" ") + ggml_op_desc(g->nodes[i]); }
            m.first = first;
        }
    }

    // node i ran alone
    void ran_alone(int i) {
        alone[i] = true;
        const ggml_tensor * t = g->nodes[i], * a = nullptr, * b = nullptr;
        const auto side = [&](auto f) { a = f(t->src[0]); b = t->src[1]; if (!a) { a = f(t->src[1]); b = t->src[0]; } return a != nullptr; }; // a: the part, b: the other operand
        switch (t->op) {
            case GGML_OP_GLU: {
                const auto of = [&](const ggml_tensor * s) { const ggml_tensor * x = own_mm(s); if (x) { return x; } x = own(s); return x && (x->op == GGML_OP_ADD || x->op == GGML_OP_ADD_ID) ? own_mm(x->src[0]) : nullptr; };
                if (t->src[1] && (a = of(t->src[0])) && (b = of(t->src[1])) && a->op == b->op && a->src[1] == b->src[1]) { say("gate, up and GLU", t, { a, b }); }
            } break;
            case GGML_OP_MUL:
                if (side([&](const ggml_tensor * s) { const ggml_tensor * x = own(s, GGML_OP_RMS_NORM); return x ? x : own(s, GGML_OP_NORM); }) && weight(b)) { say("norm and its weight", t, { a }); }
                else if (side([&](const ggml_tensor * s) { const ggml_tensor * x = own(s, GGML_UNARY_OP_SILU); if (!x) { x = own(s, GGML_UNARY_OP_SIGMOID); } return x ? x : own(s, GGML_UNARY_OP_SOFTPLUS); })) { say("gate function and product", t, { a }); }
                break;
            case GGML_OP_ADD: case GGML_OP_ADD_ID:
                if ((a = own_mm(t->src[0])) && weight(t->src[1])) { say("matmul and its bias", t, { a }); }
                else if ((a = own(t->src[1], GGML_OP_MUL)) && ((b = own(a->src[0], GGML_OP_SQR)) || (b = own(a->src[1], GGML_OP_SQR))) && own(b->src[0], GGML_OP_SIN)) { say("snake", t, { a, b }); }
                else if (t->op == GGML_OP_ADD && t->src[0]->op == GGML_OP_VIEW && t->src[1]->op == GGML_OP_VIEW && (a = through(t->src[0])) == through(t->src[1]) && a->op == GGML_OP_MUL && at.count(a) && alone[at[a]] && a->ne[1] > 1 && a->ne[2] == t->ne[1]) { say("the experts' weighted sum", t, { a }); }
                break;
            case GGML_OP_SET_ROWS: case GGML_OP_CPY:
                if ((a = own(t->src[0], GGML_OP_ROPE))) { say("rope and its write to the KV", t, { a }); }
                else if ((a = through(t->src[0])) && (a->op == GGML_OP_GATED_DELTA_NET || a->op == GGML_OP_SSM_SCAN) && at.count(a) && alone[at[a]]) { say("recurrent layer and its state", t, { a }); }
                break;
            case GGML_OP_SCALE:
                if ((a = own(t->src[0], GGML_UNARY_OP_TANH)) && (b = own(a->src[0], GGML_OP_SCALE))) { say("soft cap", t, { a, b }); }
                break;
            case GGML_OP_SQR:
                if ((a = own(t->src[0], GGML_UNARY_OP_RELU))) { say("relu squared", t, { a }); }
                break;
            case GGML_OP_UNARY:
                if (ggml_get_unary_op(t) == GGML_UNARY_OP_SILU) {
                    a = own(t->src[0]);
                    if (a && a->op == GGML_OP_ADD) { a = own(a->src[0]); }
                    if (a && a->op == GGML_OP_SSM_CONV) { say("short convolution and silu", t, { a }); }
                }
                break;
            case GGML_OP_ARGSORT:
                if ((a = through(t->src[0])) && (a->op == GGML_OP_SOFT_MAX || (a->op == GGML_OP_UNARY && ggml_get_unary_op(a) == GGML_UNARY_OP_SIGMOID)) && at.count(a) && alone[at[a]]) { say("router: weights and picks", t, { a }); }
                break;
            default: break;
        }
    }

    // a graph of the same size on a device is the same graph: looked at once
    static bool claim(int device, const ggml_cgraph * g) {
        int64_t k = g->n_nodes;
        for (int i = 0; i < g->n_nodes && i < 16; i++) { k = k * 31 + g->nodes[i]->ne[1]; }
        static std::mutex mutex;
        static std::set<std::pair<int, int64_t>> seen;
        std::lock_guard<std::mutex> lock(mutex);
        return seen.insert({ device, k }).second;
    }
    // the lines not said before
    std::vector<std::string> lines(int device) const {
        static std::mutex mutex;
        static std::set<std::string> said;
        std::lock_guard<std::mutex> lock(mutex);
        std::vector<std::string> res;
        for (const auto & [what, m] : found) {
            if (said.insert(std::to_string(device) + what).second) { res.push_back("FUSION MISSED: CUDA" + std::to_string(device) + ": " + std::to_string(m.n) + " x " + what + ". First:" + m.first); }
        }
        return res;
    }
};
