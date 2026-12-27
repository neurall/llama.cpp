#include "mtmd-split-card.h"
#include "mtmd-split.h"

#include "llama.h"

#include "../../ggml/src/ggml-matrix-split-fork.h"
#include "ggml-fork-api.h"

GGML_FORK_API size_t ggml_backend_pool_left_fork(ggml_backend_dev_t dev); // ggml-backend.cpp
LLAMA_API size_t llama_layer_pool_room_fork(ggml_backend_dev_t dev);      // src/llama-moecache-fork.cpp (no header edit)

static constexpr double MIB = 1024.0 * 1024.0;

mtmd_split_cards::mtmd_split_cards(ggml_backend_t first, ggml_backend_t host) : host(host) {
    ggml_backend_dev_t dev = ggml_backend_get_device(first);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    cards.emplace_back();
    cards.back().backend = first;
    for (size_t i = 0; ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU && i < ggml_backend_reg_dev_count(reg); i++) {
        ggml_backend_dev_t other = ggml_backend_reg_dev_get(reg, i);
        if (other != dev && ggml_backend_dev_type(other) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            card c;
            c.owned.reset(ggml_backend_dev_init(other, nullptr));
            c.backend = c.owned.get();
            if (c.backend) {
                cards.push_back(std::move(c));
            }
        }
    }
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
    for (auto & c : cards) {
        c.parts.clear();
        c.buf.reset();
        c.scratch.reset();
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

bool mtmd_split_cards::prepare(const std::map<std::string, ggml_tensor *> & weights, const std::string & prefix, int64_t d_head, const std::vector<build_t> & builds) {
    close();
    this->d_head = d_head;
    block = 1;
    std::vector<ggml_tensor *> all;
    for (const auto & [name, t] : weights) {
        if (name.rfind(prefix, 0) == 0) {
            GGML_ASSERT(ggml_backend_buffer_is_host(t->buffer) && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            block = std::max(block, ggml_blck_size(t->type));
            all.push_back(t);
        }
    }
    // small ones first: sending them costs a copy each and hardly any room
    std::stable_sort(all.begin(), all.end(), [](const ggml_tensor * a, const ggml_tensor * b) { return ggml_nbytes(a) < ggml_nbytes(b); });
    shares.assign(cards.size(), 1.0f); // shortcut: equal parts; by the measured speeds of the cards once the planner picks this way for unequal ones

    std::vector<ggml_backend_t> used;
    for (auto & c : cards) {
        llama_layer_pool_room_fork(ggml_backend_get_device(c.backend)); // opens the pool of a card that no model has used
        used.push_back(c.backend);
    }
    auto leaf = [](const ggml_tensor * t, void * ud) {
        const auto & me = *(const mtmd_split_cards *) ud;
        const auto rule = mtmd_split_rule_of(t->name, t->ne[0], me.d_head, me.block);
        return mtmd_split_state(rule, rule.axis < 0 ? 0 : t->ne[rule.axis], me.shares);
    };
    auto part = [](const ggml_tensor * t, size_t j, void * ud) -> ggml_tensor * {
        const auto & parts = ((const mtmd_split_cards *) ud)->cards[j].parts;
        const auto it = parts.find(t);
        return it == parts.end() ? nullptr : it->second;
    };
    split = ggml_msplit_new(used.data(), used.size(), host, leaf, part, this);
    ggml_msplit_late(split, true);

    // the graphs take their room first, with every part on its way through it; the rest of the pools holds parts that stay
    std::vector<size_t> scratch(cards.size(), 0);
    for (const auto & build : builds) {
        if (!ggml_msplit_cut(split, build())) {
            close();
            return false;
        }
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
        ggml_init_params params = { /*.mem_size =*/ ggml_tensor_overhead() * (all.size() + 1), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        c.ctx.reset(ggml_init(params));
        ggml_context_ptr shapes(ggml_init(params));
        const size_t left = ggml_backend_pool_left_fork(dev), align = ggml_backend_buft_get_alignment(buft);
        size_t took = 0, whole = 0;
        std::map<const ggml_tensor *, ggml_tensor *> parts;
        for (ggml_tensor * t : all) {
            const auto     st = leaf(t, this);
            ggml_tensor *  p  = ggml_msplit_part_shape(shapes.get(), t, &st, cards.size(), j);
            const size_t   n  = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, p), align);
            whole += n;
            if (took + n > left) {
                continue;
            }
            took += n;
            p = ggml_msplit_part_shape(c.ctx.get(), t, &st, cards.size(), j);
            ggml_set_name(p, t->name);
            parts[t] = p;
        }
        if (!parts.empty()) {
            c.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(c.ctx.get(), buft));
            if (!c.buf) {
                close();
                return false;
            }
            ggml_backend_buffer_set_usage(c.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (auto & [t, p] : parts) {
                const auto st = leaf(t, this);
                ggml_msplit_send_part(split, j, t, p, &st);
            }
            ggml_backend_synchronize(c.backend);
        }
        c.parts = std::move(parts);
        LOG_INF("%s: matrix split: %s computes its part of every matrix: %.1f of the %.1f MiB of its parts stay there, %.1f MiB of work, %.1f MiB for the kernels\n", __func__,
                ggml_backend_dev_name(dev), took / MIB, whole / MIB, ggml_msplit_peak(split, j) / MIB, scratch[j] / MIB);
    }
    return true;
}

ggml_cgraph * mtmd_split_cards::cut(const build_t & build) {
    ggml_cgraph * gf = build();
    return ggml_msplit_cut(split, gf) ? gf : nullptr;
}

bool mtmd_split_cards::run() {
    for (auto & c : cards) {
        lend_scratch(c, true);
    }
    return ggml_msplit_run(split) == GGML_STATUS_SUCCESS;
}
