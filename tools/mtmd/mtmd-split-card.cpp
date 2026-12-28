#include "mtmd-split-card.h"
#include "mtmd-split.h"
#include "mtmd-subcontext.h"

#include "llama.h"
#include "llama-fork.h"

#include "../../ggml/src/ggml-matrix-split-fork.h"
#include "ggml-fork-api.h"

GGML_FORK_API size_t ggml_backend_pool_left_fork(ggml_backend_dev_t dev); // ggml-backend.cpp
LLAMA_API size_t llama_layer_pool_room_fork(ggml_backend_dev_t dev);      // src/llama-moecache-fork.cpp (no header edit)
double llama_link_gbs_fork(ggml_backend_dev_t dev);                       // src/llama-gpu-probe-fork.cpp

static constexpr double MIB = 1024.0 * 1024.0;

void mtmd_no_recording(ggml_backend_t backend) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto fn = reg ? (void (*)(ggml_backend_t, bool)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fork_no_recording_fork") : nullptr;
    if (fn) {
        fn(backend, true);
    }
}

mtmd_split_cards::mtmd_split_cards(ggml_backend_t first, ggml_backend_t host) : host(host) {
    ggml_backend_dev_t dev = ggml_backend_get_device(first);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    cards.emplace_back();
    cards.back().backend = first;
    for (size_t i = 0; ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU && i < ggml_backend_reg_dev_count(reg); i++) {
        ggml_backend_dev_t other = ggml_backend_reg_dev_get(reg, i);
        if (other != dev && ggml_backend_dev_type(other) == GGML_BACKEND_DEVICE_TYPE_GPU && !mtmd_pool_on(other)) { // a chat model has the pool of that card
            card c;
            c.owned.reset(ggml_backend_dev_init(other, nullptr));
            c.backend = c.owned.get();
            if (c.backend) {
                mtmd_no_recording(c.backend);
                cards.push_back(std::move(c));
            }
        }
    }
}

std::vector<ggml_backend_t> mtmd_split_cards::backends() const {
    std::vector<ggml_backend_t> res;
    for (const auto & c : cards) {
        res.push_back(c.backend);
    }
    return res;
}

mtmd_split_cards::~mtmd_split_cards() {
    close();
}

void mtmd_split_cards::close() {
    for (auto & c : cards) {
        ggml_backend_synchronize(c.backend);
        lend_scratch(c, false);
    }
    ggml_msplit_free(split);
    split = nullptr;
    cut_as.clear();
    for (auto & c : cards) {
        c.parts.clear();
        c.buf.reset();
        c.scratch.reset();
        c.work.reset();
        c.ctx.reset();
    }
}

void mtmd_split_cards::lend_scratch(card & c, bool on) {
    ggml_backend_dev_t dev = ggml_backend_get_device(c.backend);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto fn = (size_t (*)(int, ggml_backend_buffer_t, size_t, size_t, ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fork_scratch_fork");
    if (!fn || !c.scratch) {
        return;
    }
    int index = 0;
    while (ggml_backend_reg_dev_get(reg, index) != dev) {
        index++;
    }
    if (on) {
        fn(index, c.scratch.get(), 0, ggml_backend_buffer_get_size(c.scratch.get()), c.backend);
    } else {
        fn(index, nullptr, 0, 0, nullptr);
    }
}

bool mtmd_split_cards::measure(const std::vector<double> & seconds, double work) {
    speeds.clear();
    if (seconds.size() != cards.size()) {
        return false;
    }
    for (size_t j = 0; j < cards.size(); j++) {
        ggml_backend_dev_t dev = ggml_backend_get_device(cards[j].backend);
        mtmd_plan_card s;
        s.compute = seconds[j];
        s.room    = std::max(0.0, (double) llama_layer_pool_room_fork(dev) - work);
        s.link    = llama_link_gbs_fork(dev) * 1e9; // shortcut: each card alone; measure them together when cards share a link (chipset slots)
        if (!(s.link > 0.0) || !(s.compute > 0.0)) {
            speeds.clear();
            return false;
        }
        speeds.push_back(s);
    }
    return true;
}

bool mtmd_split_cards::ahead() {
    const char * o = llama_moe_get_opt("dense-prefetch"); // the switch of the text models
    return !o || atoi(o) != 0;
}

double mtmd_split_cards::seconds(size_t n_passes) const {
    std::vector<double> sent, part;
    for (const auto & c : cards) {
        sent.push_back((double) (c.whole - c.here) * n_passes);
        part.push_back(c.whole > 0 ? (double) (c.whole - c.here) / c.whole : 0.0);
    }
    return mtmd_plan_split(speeds, shares, sent, part, sums, goes_ahead);
}

size_t mtmd_split_cards::sent() const {
    size_t res = 0;
    for (const auto & c : cards) {
        res += c.whole - c.here;
    }
    return res;
}

ggml_msplit_state mtmd_split_cards::cut_of(const ggml_tensor * t) const {
    const auto rule = mtmd_split_rule_of(t->name, t->ne[0], d_head, block);
    return mtmd_split_state(rule, rule.axis < 0 ? 0 : t->ne[rule.axis], shares);
}

bool mtmd_split_cards::prepare(const std::map<std::string, ggml_tensor *> & weights, const std::string & prefix, int64_t d_head, const std::vector<build_t> & builds) {
    close();
    this->d_head = d_head;
    block = 1;
    all.clear();
    graphs = builds;
    for (const auto & [name, t] : weights) {
        if (name.rfind(prefix, 0) == 0) {
            GGML_ASSERT(ggml_backend_buffer_is_host(t->buffer) && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            block = std::max(block, ggml_blck_size(t->type));
            all.push_back(t);
        }
    }
    // small ones first: sending them costs a copy each and hardly any room
    std::stable_sort(all.begin(), all.end(), [](const ggml_tensor * a, const ggml_tensor * b) { return ggml_nbytes(a) < ggml_nbytes(b); });
    shares.assign(cards.size(), 1.0f);
    if (speeds.size() == cards.size()) {
        double bytes = 0.0;
        for (const ggml_tensor * t : all) {
            bytes += ggml_nbytes(t);
        }
        std::vector<mtmd_plan_card> per_pass = speeds;
        for (auto & s : per_pass) {
            s.compute /= builds.size();
        }
        shares = mtmd_plan_shares(per_pass, bytes);
    }

    for (auto & c : cards) {
        llama_layer_pool_room_fork(ggml_backend_get_device(c.backend)); // opens the pool of a card that no model has used
    }
    goes_ahead = ahead();
    open();

    // the graphs take their room first, with every part on its way through it; the rest of the pools holds parts that stay
    std::vector<size_t> scratch(cards.size(), 0);
    sums = 0.0;
    for (const auto & build : builds) {
        if (!ggml_msplit_cut(split, build())) {
            close();
            return false;
        }
        goes_ahead = goes_ahead && ggml_msplit_short(split) < 0;
        sums += (double) ggml_msplit_sum_bytes(split);
        for (size_t j = 0; j < cards.size(); j++) {
            scratch[j] = std::max(scratch[j], ggml_msplit_scratch(split, j));
        }
    }
    for (size_t j = 0; j < cards.size(); j++) {
        card & c = cards[j];
        ggml_backend_dev_t         dev  = ggml_backend_get_device(c.backend);
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(c.backend);
        if (scratch[j] > 0) {
            c.scratch.reset(ggml_backend_buft_alloc_buffer(buft, scratch[j]));
            if (!c.scratch) {
                close();
                return false;
            }
        }
        lend_scratch(c, true);
        keep(j, ggml_backend_pool_left_fork(dev));
    }
    return true;
}

void mtmd_split_cards::open() {
    std::vector<ggml_backend_t> used;
    for (auto & c : cards) {
        used.push_back(c.backend);
    }
    auto leaf = [](const ggml_tensor * t, void * ud) {
        return ((const mtmd_split_cards *) ud)->cut_of(t);
    };
    auto part = [](const ggml_tensor * t, size_t j, void * ud) -> ggml_tensor * {
        const auto & parts = ((const mtmd_split_cards *) ud)->cards[j].parts;
        const auto it = parts.find(t);
        return it == parts.end() ? nullptr : it->second;
    };
    ggml_msplit_free(split);
    split = ggml_msplit_new(used.data(), used.size(), host, leaf, part, this);
    ggml_msplit_late(split, true);
    ggml_msplit_late_ahead(split, goes_ahead);
}

void mtmd_split_cards::keep(size_t j, size_t bytes) {
    card & c = cards[j];
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(c.backend);
    const size_t align = ggml_backend_buft_get_alignment(buft);
    ggml_init_params params = { /*.mem_size =*/ ggml_tensor_overhead() * (all.size() + 1), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    c.parts.clear();
    c.ctx.reset(ggml_init(params));
    ggml_context_ptr shapes(ggml_init(params));
    c.here = c.whole = 0;
    for (ggml_tensor * t : all) {
        const auto    st = cut_of(t);
        ggml_tensor * p  = ggml_msplit_part_shape(shapes.get(), t, &st, cards.size(), j);
        const size_t  n  = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, p), align);
        c.whole += n;
        if (c.here + n > bytes) {
            continue;
        }
        c.here += n;
        p = ggml_msplit_part_shape(c.ctx.get(), t, &st, cards.size(), j);
        ggml_set_name(p, t->name);
        c.parts[t] = p;
    }
}

// The graphs were measured with every part on its way. With parts that stay the others lie differently, and that may take more: 356 instead of 350 MiB, the split
// was given up in its first step (Wan 2.2 on two 2 GB cards, 2026-12-28). So the parts take their place first, each graph is cut in what they leave, and a card that
// has too little for one keeps a part less
bool mtmd_split_cards::place() {
    open(); // the memory of the measured graphs goes back to the pools
    for (auto & c : cards) {
        if (c.scratch) { // it lay behind those graphs: to the front, so that the rest is one piece
            const size_t n = ggml_backend_buffer_get_size(c.scratch.get());
            lend_scratch(c, false);
            c.scratch.reset();
            c.scratch.reset(ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(c.backend), n));
            if (!c.scratch) {
                close();
                return false;
            }
        }
    }
    auto lay = [&](size_t j) {
        card & c = cards[j];
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(c.backend);
        c.work.reset();
        c.buf.reset();
        if (!c.parts.empty()) {
            c.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(c.ctx.get(), buft));
            if (!c.buf) {
                return false;
            }
            ggml_backend_buffer_set_usage(c.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        const size_t room = ggml_backend_pool_left_fork(ggml_backend_get_device(c.backend));
        c.work.reset(room > 0 ? ggml_backend_buft_alloc_buffer(buft, room) : nullptr);
        if (!c.work) {
            return false;
        }
        ggml_msplit_place(split, j, c.work.get(), 0, room);
        return true;
    };
    for (size_t j = 0; j < cards.size(); j++) {
        if (!lay(j)) {
            close();
            return false;
        }
    }
    for (size_t i = 0; i < graphs.size(); i++) {
        while (!ggml_msplit_cut(split, graphs[i]()) || (goes_ahead && ggml_msplit_short(split) >= 0)) {
            const int j = ggml_msplit_short(split);
            if (j < 0 || cards[j].parts.empty()) {
                close();
                return false;
            }
            keep(j, cards[j].here - 1);
            if (!lay(j)) {
                close();
                return false;
            }
            i = 0; // the graphs before this one lie differently now
        }
    }
    for (size_t j = 0; j < cards.size(); j++) {
        card & c = cards[j];
        for (auto & [t, p] : c.parts) {
            const auto st = cut_of(t);
            ggml_msplit_send_part(split, j, t, p, &st);
        }
        ggml_backend_synchronize(c.backend);
        LOG_INF("%s: matrix split: %s computes %.0f %% of every matrix: %.1f of the %.1f MiB of its parts stay there, %.1f MiB of work, %.1f MiB for the kernels\n", __func__,
                ggml_backend_dev_name(ggml_backend_get_device(c.backend)), 100.0 * shares[j] / std::accumulate(shares.begin(), shares.end(), 0.0f), c.here / MIB, c.whole / MIB, ggml_msplit_peak(split, j) / MIB, (c.scratch ? ggml_backend_buffer_get_size(c.scratch.get()) : 0) / MIB);
    }
    return true;
}

ggml_cgraph * mtmd_split_cards::cut(const build_t & build, const std::string & as) {
    if (!as.empty() && as == cut_as) {
        return cut_gf;
    }
    cut_as.clear();
    ggml_cgraph * gf = build();
    if (!ggml_msplit_cut(split, gf)) {
        return nullptr;
    }
    cut_as = as;
    return cut_gf = gf;
}

bool mtmd_split_cards::run() {
    for (auto & c : cards) {
        lend_scratch(c, true);
    }
    return ggml_msplit_run(split) == GGML_STATUS_SUCCESS;
}
