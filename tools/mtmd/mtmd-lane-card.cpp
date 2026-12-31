#include "mtmd-lane-card.h"
#include "../../src/llama-cardstat-fork.h"
#include "mtmd-subcontext.h"

#include "llama.h"

#include "../../src/llama-layerlist-fork.h"

#include <algorithm>
#include <unordered_map>

// src/llama-context.cpp, src/llama-moecache-fork.cpp (no header edit)
LLAMA_API void   llama_media_ring_fork(ggml_backend_sched_t sched);
extern "C" GGML_API void ggml_backend_sched_land_ahead_fork(ggml_backend_sched_t sched, bool on); // ggml-backend.cpp
LLAMA_API bool   llama_media_lend_fork(ggml_backend_sched_t sched, ggml_backend_t backend, size_t bytes, size_t * was);
LLAMA_API void   llama_media_scratch_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev);
LLAMA_API void   llama_media_return_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev, size_t was);
LLAMA_API size_t llama_layer_pool_room_fork(ggml_backend_dev_t dev);
LLAMA_API size_t llama_layer_pool_need_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev, size_t graph, size_t cap);
LLAMA_API size_t llama_layer_pool_front_fork(ggml_backend_dev_t dev);
LLAMA_API bool   llama_layer_pool_lay_fork(const llama_layer_list_fork & ll, size_t front);
LLAMA_API void   llama_layer_pool_close_fork(void);

// ggml/src/ggml-backend.cpp
extern "C" GGML_API void ggml_backend_sched_reserve_size_placed_fork(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes);
extern "C" GGML_API bool ggml_backend_sched_dense_known_fork(ggml_backend_sched_t sched); // ggml-backend.cpp: the graph is worth placing once more

void mtmd_lane_order(ggml_cgraph * gf, const std::function<int(ggml_tensor *)> & card_of) {
    const int n = ggml_graph_n_nodes(gf);
    ggml_tensor ** nodes = ggml_graph_nodes(gf);
    struct state { int card; bool done; };
    std::unordered_map<const ggml_tensor *, state> ops;
    std::vector<std::vector<ggml_tensor *>> todo;
    int card = 0;
    for (int i = n - 1; i >= 0; i--) {
        const int own = card_of(nodes[i]);
        card = own < 0 ? card : own;
        if ((int) todo.size() <= card) {
            todo.resize(card + 1);
        }
        todo[card].push_back(nodes[i]); // the first one at the end
        ops[nodes[i]] = { card, false };
    }
    auto any_source = [&](const ggml_tensor * t, const std::function<bool(const state &)> & is) {
        auto of = [&](const ggml_tensor * s) {
            const auto it = s && s != t ? ops.find(s) : ops.end(); // a cast names itself as its target
            return it != ops.end() && is(it->second);
        };
        return of(t->view_src) || std::any_of(t->src, t->src + GGML_MAX_SRC, of);
    };
    // the first operation of the old order that is left is always ready: each round takes one at least
    for (int i = 0; i < n;) {
        const int before = i;
        for (int j = 0; j < (int) todo.size(); j++) {
            auto & left = todo[j];
            while (!left.empty() && !any_source(left.back(), [](const state & s) { return !s.done; })) {
                ggml_tensor * t = left.back();
                left.pop_back();
                ops[t].done = true;
                nodes[i++] = t;
                // a turn ends in front of a large operation, and in front of one that reads what another card made: that travels while the cards compute what comes first here
                if (!left.empty() && (left.back()->op == GGML_OP_MUL_MAT || left.back()->op == GGML_OP_CONV_2D || any_source(left.back(), [&](const state & s) { return s.card != j; }))) {
                    break;
                }
            }
        }
        GGML_ASSERT(i > before);
    }
}

int mtmd_lane_cards::card_of(ggml_tensor * t) const {
    const auto it = std::find(backends.begin(), backends.end() - 1, ggml_backend_sched_get_tensor_backend(sched.get(), t));
    return it == backends.end() - 1 ? -1 : (int) (it - backends.begin());
}

std::vector<size_t> mtmd_lane_cards::active() const {
    std::vector<size_t> res;
    for (size_t j = 0; j < borders.size(); j++) {
        if (borders[j] > (j == 0 ? 0 : borders[j - 1])) {
            res.push_back(j);
        }
    }
    return res;
}

bool mtmd_lane_cards::has_weights(size_t j) const {
    return is_laid && std::none_of(order.begin(), order.end(), [&](const ggml_tensor * t) { return ggml_backend_buffer_is_host(weights[j].at(t->name)->buffer); });
}

bool mtmd_lane_cards::all_there() const {
    const auto used = active();
    return std::all_of(used.begin(), used.end(), [this](size_t j) { return has_weights(j); });
}

ggml_cgraph * mtmd_lane_cards::built(const build_t & build) const {
    ggml_cgraph * gf = build();
    if (!apart || !all_there()) { // else each card gets its part in one piece, and all pieces run at once
        mtmd_lane_order(gf, [this](ggml_tensor * t) { return card_of(t); });
    }
    return gf;
}

std::vector<double> mtmd_lane_cards::effort(const build_t & build) const {
    std::vector<double> res(n_cards(), 0.0);
    ggml_backend_sched_reset(sched.get());
    ggml_cgraph * gf = build();
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        const int j = card_of(t);
        if (j >= 0 && (t->op == GGML_OP_CONV_2D || t->op == GGML_OP_MUL_MAT)) {
            res[j] += (double) ggml_nelements(t) * t->src[0]->ne[0] * (t->op == GGML_OP_CONV_2D ? t->src[0]->ne[1] * t->src[0]->ne[2] : 1);
        }
    }
    ggml_backend_sched_reset(sched.get());
    return res;
}

mtmd_lane_cards::mtmd_lane_cards(const std::vector<ggml_backend_t> & cards, ggml_backend_t host) : backends(cards) {
    backends.push_back(host);
    std::vector<ggml_backend_buffer_type_t> bufts;
    for (ggml_backend_t b : backends) {
        bufts.push_back(ggml_backend_get_default_buffer_type(b));
    }
    if (ggml_backend_buffer_type_t pinned = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(cards[0]))) {
        bufts.back() = pinned; // as in mtmd_backends: a card reads inputs out of pageable memory at 1.5 GB/s
    }
    sched.reset(ggml_backend_sched_new(backends.data(), bufts.data(), (int) backends.size(), MTMD_SCHED_OPS * cards.size(), false, true));
    llama_media_ring_fork(sched.get()); // a ring on each card
    ggml_backend_sched_land_ahead_fork(sched.get(), true);
    was.assign(n_cards(), 0);
    kept.assign(n_cards(), 0);
    lent.assign(n_cards(), false);
}

mtmd_lane_cards::~mtmd_lane_cards() {
    done();
    if (is_laid) {
        llama_layer_pool_close_fork(); // the tensors are at their own places again before the ones of the other cards go
    }
}

void mtmd_lane_cards::set_weights(const std::map<std::string, ggml_tensor *> & all, const std::vector<std::string> & prefixes, const std::set<const ggml_tensor *> & ahead) {
    weights.assign(n_cards(), all);
    order.clear();
    for (const auto & [name, t] : all) {
        const bool own = std::any_of(prefixes.begin(), prefixes.end(), [&](const std::string & p) { return name.rfind(p, 0) == 0; });
        if (own && std::find(order.begin(), order.end(), t) == order.end()) { // one tensor may serve many names (one_layer_of)
            order.push_back(t);
        }
    }
    std::stable_sort(order.begin(), order.end(), [](const ggml_tensor * a, const ggml_tensor * b) { return ggml_nbytes(a) < ggml_nbytes(b); });
    for (size_t j = 1; j < n_cards(); j++) {
        ggml_init_params params = { /*.mem_size =*/ ggml_tensor_overhead() * (order.size() + 1), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ctx.emplace_back(ggml_init(params));
        for (ggml_tensor * t : order) {
            ggml_tensor * d = ggml_dup_tensor(ctx.back().get(), t);
            ggml_set_name(d, t->name);
            d->buffer = t->buffer;
            d->data   = t->data;
            weights[j][t->name] = d;
        }
    }
    bytes = always = 0.0;
    for (const ggml_tensor * t : order) {
        (ahead.count(t) ? always : bytes) += ggml_nbytes(t);
    }
    order.erase(std::remove_if(order.begin(), order.end(), [&](const ggml_tensor * t) { return ahead.count(t) > 0; }), order.end());
}

// cap: what the ring for the weights that go ahead may end at on each card
std::vector<size_t> mtmd_lane_cards::bytes_of(const build_t & build, const std::function<size_t(size_t card)> & cap) {
    std::vector<size_t> sizes(backends.size(), 0), res;
    ggml_backend_sched_reset(sched.get());
    ggml_backend_sched_reserve_size_placed_fork(sched.get(), built(build), sizes.data());
    for (size_t j = 0; j < n_cards(); j++) {
        res.push_back(kept[j] + llama_layer_pool_need_fork(sched.get(), dev(j), sizes[j], cap(j)));
    }
    ggml_backend_sched_reset(sched.get());
    return res;
}

double mtmd_lane_cards::has(size_t j) const {
    return (double) (is_laid ? llama_layer_pool_front_fork(dev(j)) : llama_layer_pool_room_fork(dev(j)));
}

std::vector<double> mtmd_lane_cards::needs(const build_t & build, bool places) {
    look();
    need = bytes_of(build, [&](size_t) { return places ? SIZE_MAX / 2 : 0; });
    return { need.begin(), need.end() };
}

void mtmd_lane_cards::look() {
    room.clear();
    for (size_t j = 0; j < n_cards(); j++) {
        room.push_back(llama_layer_pool_room_fork(dev(j)));
    }
}

bool mtmd_lane_cards::measure(const build_t & build, bool whole) {
    look();
    need = bytes_of(build, [&](size_t j) { return room[j] > kept[j] ? room[j] - kept[j] : 0; });
    return has_room(whole);
}

size_t mtmd_lane_cards::there(size_t card) const {
    size_t res = 0;
    for (const ggml_tensor * t : order) {
        const ggml_tensor * d = weights[card].at(t->name);
        res += ggml_backend_buffer_is_host(d->buffer) ? 0 : ggml_nbytes(d);
    }
    return res;
}

bool mtmd_lane_cards::has_room(bool whole) const {
    const auto used = active();
    return std::all_of(used.begin(), used.end(), [&](size_t j) {
        return need[j] + (whole ? (size_t) bytes - there(j) : 0) <= (is_laid ? llama_layer_pool_front_fork(dev(j)) : room[j]);
    });
}

std::vector<gpu_share> mtmd_lane_cards::report() const {
    std::vector<gpu_share> res(n_cards());
    for (size_t j : active()) {
        res[j].weights = bytes + always;
        res[j].there   = (double) there(j);
        res[j].in_ram  = always;
        res[j].state   = (double) kept[j];
        res[j].work    = (double) (need[j] - kept[j]);
    }
    return res;
}

double mtmd_lane_cards::sent(size_t card) const {
    return std::max(0.0, bytes - (double) (room[card] - need[card]));
}

bool mtmd_lane_cards::stands() const {
    return all_there() && has_room(/* whole */ true);
}

size_t mtmd_lane_cards::front() const {
    return llama_layer_pool_front_fork(dev(0));
}

bool mtmd_lane_cards::lay(const build_t & build) {
    const auto used = active();
    llama_layer_list_fork list;
    list.owner     = this;
    list.n_layer   = (int) used.size();
    list.ram_fixed = true;
    size_t front = 0;
    for (size_t i = 0; i < used.size(); i++) {
        list.devs.push_back(dev(used[i]));
        list.layer_dev.push_back(dev(used[i])); // the network of a card is one layer of the list
        for (ggml_tensor * t : order) {
            list.add(weights[used[i]].at(t->name), (int) i, -1, 0);
        }
        front = std::max(front, need[used[i]]);
    }
    // the blocks of the pool and the scratch of the operations are known only when it stands: again with what was missing then
    for (int n = 0; n < 3; n++) {
        for (size_t j : used) {
            if (front > room[j]) {
                return false;
            }
        }
        if (!llama_layer_pool_lay_fork(list, front)) {
            return false;
        }
        is_laid = true;
        const std::vector<size_t> had = room;
        measure(build);
        room = had;
        size_t more = 0;
        for (size_t j : used) {
            if (need[j] > llama_layer_pool_front_fork(dev(j))) {
                more = std::max(more, need[j]);
            }
        }
        if (more == 0) {
            for (size_t j : used) {
                LOG_INF("%s: %s: %s computes %d to %d: %.1f of the %.1f MiB of the network stay there, %.1f MiB of work\n", __func__, what, ggml_backend_dev_name(dev(j)),
                        j == 0 ? 0 : borders[j - 1], borders[j], there(j) / 1048576.0, bytes / 1048576.0, need[j] / 1048576.0);
            }
            return true;
        }
        front = std::max(more, front + 1);
    }
    return false;
}

ggml_cgraph * mtmd_lane_cards::alloc(const build_t & build, const std::string & as) {
    if (!as.empty() && as == placed_as && !ggml_backend_sched_dense_known_fork(sched.get())) {
        return placed_gf;
    }
    done();
    std::vector<size_t> sizes(backends.size(), 0);
    ggml_backend_sched_reset(sched.get());
    ggml_backend_sched_reserve_size_placed_fork(sched.get(), built(build), sizes.data());
    for (size_t j = 0; j < n_cards(); j++) {
        if (sizes[j] == 0) {
            continue; // this graph has nothing for the card: the first frame of a clip
        }
        lent[j] = llama_media_lend_fork(sched.get(), backends[j], sizes[j], &was[j]);
        if (!lent[j] && (j == 0 || is_laid)) { // else the scheduler takes the room of its graph by itself
            done();
            return nullptr;
        }
    }
    // the reserve splits the graph in place, so it is built again after it
    ggml_backend_sched_reset(sched.get());
    if (!ggml_backend_sched_reserve(sched.get(), built(build))) {
        done();
        return nullptr;
    }
    ggml_backend_sched_reset(sched.get());
    ggml_cgraph * gf = built(build);
    if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
        done();
        return nullptr;
    }
    for (size_t j = 0; j < n_cards(); j++) {
        if (lent[j]) {
            llama_media_scratch_fork(sched.get(), dev(j));
        }
    }
    placed_as = as;
    placed_gf = gf;
    return gf;
}

std::vector<double> mtmd_lane_cards::time(ggml_cgraph * gf) const {
    long before = 0, after = 0;
    ggml_backend_sched_card_stats(nullptr, 0, &before);
    ggml_backend_sched_card_stats_all(true);
    const int64_t t0 = ggml_time_us();
    const bool ok = ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS;
    const double all = (ggml_time_us() - t0) / 1e6;
    ggml_backend_sched_card_stats_all(false);
    if (!ok) {
        return {};
    }
    std::vector<double> res(n_cards(), 0.0);
    if (n_cards() == 1) {
        res[0] = all;
        return res;
    }
    std::vector<sched_card_stat> stats(backends.size());
    const int n = ggml_backend_sched_card_stats(stats.data(), (int) stats.size(), &after);
    for (int i = 0; after != before && i < n; i++) {
        const auto it = std::find(backends.begin(), backends.end() - 1, stats[i].backend);
        if (it != backends.end() - 1) {
            res[it - backends.begin()] = stats[i].dense_us / 1e6;
        }
    }
    return res;
}

void mtmd_lane_cards::done() {
    placed_as.clear();
    for (size_t j = 0; j < n_cards(); j++) {
        if (lent[j]) {
            llama_media_return_fork(sched.get(), dev(j), was[j]);
            lent[j] = false;
        }
    }
}
