#include "mtmd-stage-card.h"

#include "../../ggml/src/ggml-read-fork.h"

#include <cstdio>
#include <stdexcept>

static void forget_places(ggml_context * ctx) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        t->buffer = nullptr;
        t->data   = nullptr;
    }
}

void mtmd_stage_card::add_weights(const std::string & name, const mtmd_model & model, const std::vector<std::string> & prefixes) {
    mtmd_stage_part & part = parts[name];
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * model.cbx_tensors.size(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    part.ctx.reset(ggml_init(params));
    for (const auto & [key, t] : model.cbx_tensors) {
        for (const auto & prefix : prefixes) {
            if (key.rfind(prefix, 0) == 0) {
                part.tensors[key] = ggml_dup_tensor(part.ctx.get(), t);
                ggml_set_name(part.tensors[key], key.c_str());
                break;
            }
        }
    }
    part.fill = [this, &part, &model]() {
        std::vector<std::pair<ggml_tensor *, size_t>> from_drive;
        for (const auto & [key, t] : part.tensors) {
            const ggml_tensor * src = model.cbx_tensors.at(key);
            if (src->data) {
                GGML_ASSERT(ggml_backend_buffer_is_host(src->buffer)); // with a pool the weights wait in pinned memory
                ggml_backend_tensor_set(t, src->data, 0, ggml_nbytes(t));
            } else {
                from_drive.emplace_back(t, model.drive_offsets.at(key));
            }
        }
        if (!from_drive.empty()) {
            mtmd_read_from_drive(model.drive_path, std::move(from_drive), device());
        }
    };
}

size_t mtmd_stage_card::bytes(const std::string & name) const {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(device());
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t res = 0;
    ggml_context * ctx = parts.at(name).ctx.get();
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        res = GGML_PAD(res, align) + ggml_backend_buft_get_alloc_size(buft, t);
    }
    return GGML_PAD(res, (size_t) 4096); // as the pool rounds it
}

size_t mtmd_stage_card::measure(const std::vector<std::function<ggml_cgraph * ()>> & builds) {
    // tensors without a place would count as part of the graph: they get an address that nobody reads
    ggml_backend_buffer_ptr nowhere(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(device()), 0));
    std::vector<ggml_context *> marked;
    for (auto & [name, part] : parts) {
        ggml_tensor * first = ggml_get_first_tensor(part.ctx.get());
        if (!first || first->buffer) {
            continue;
        }
        marked.push_back(part.ctx.get());
        for (ggml_tensor * t = first; t; t = ggml_get_next_tensor(part.ctx.get(), t)) {
            t->buffer = nowhere.get();
            t->data   = (void *) (uintptr_t) 4096;
        }
    }
    ggml_backend_sched_t sched = backends.sched.get();
    std::vector<size_t> sizes(ggml_backend_sched_get_n_backends(sched), 0);
    size_t res = 0;
    for (const auto & build : builds) {
        ggml_backend_sched_reset(sched);
        ggml_backend_sched_reserve_size(sched, build(), sizes.data());
        res = std::max(res, sizes[0]);
    }
    ggml_backend_sched_reset(sched);
    for (ggml_context * ctx : marked) {
        forget_places(ctx);
    }
    return res;
}

bool mtmd_stage_card::fits(size_t bytes) {
    return !pooled() || mtmd_pool_fits(device(), bytes);
}

bool mtmd_stage_card::take(const std::string & name) {
    place p;
    p.part = &parts.at(name);
    ggml_context * ctx = p.part->ctx.get();
    if (pooled()) {
        p.hold = std::make_unique<mtmd_pool_hold>();
        if (!p.hold->take(device(), ctx)) {
            return false;
        }
    } else {
        p.buf.reset(ggml_backend_alloc_ctx_tensors(ctx, backends.backend));
        if (!p.buf) {
            forget_places(ctx);
            return false;
        }
    }
    if (p.part->fill) {
        try {
            p.part->fill();
        } catch (...) {
            forget_places(ctx);
            throw;
        }
    }
    places.push_back(std::move(p));
    return true;
}

void mtmd_stage_card::give_back() {
    forget_places(places.back().part->ctx.get());
    places.pop_back();
}

void mtmd_read_from_drive(const std::string & path, std::vector<std::pair<ggml_tensor *, size_t>> tensors, ggml_backend_dev_t dev) {
    const size_t align  = direct_align();
    const size_t n_land = (32u << 20) - align; // with the alignment 32 MiB, the most that a card may use to land data in RAM

    std::unique_ptr<FILE, int (*)(FILE *)> file(ggml_fopen(path.c_str(), "rb"), fclose);
    if (!file) {
        throw std::runtime_error("failed to open " + path);
    }
#ifdef _WIN32
    const int fd = _fileno(file.get());
#else
    const int fd = fileno(file.get());
#endif
    const int fd_direct = open_direct_fd(fd);
    // the file system may have no direct reads
    struct closer {
        int fd;
        ~closer() {
            if (fd >= 0) {
#ifdef _WIN32
                _close(fd);
#else
                close(fd);
#endif
            }
        }
    } close_direct { fd_direct };

    ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
    ggml_backend_buffer_ptr land(ggml_backend_buft_alloc_buffer(buft ? buft : ggml_backend_cpu_buffer_type(), n_land + align));
    if (!land) {
        throw std::runtime_error("no memory to read " + path);
    }
    char * base = (char *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(land.get()), align);

    std::sort(tensors.begin(), tensors.end(), [](const auto & a, const auto & b) { return a.second < b.second; });
    size_t end_all = 0;
    for (const auto & [t, offset] : tensors) {
        end_all = std::max(end_all, offset + ggml_nbytes(t));
    }
    size_t i = 0;       // the first tensor that is not complete
    size_t done = 0;    // of it
    while (i < tensors.size()) {
        const size_t begin = (tensors[i].second + done) / align * align;
        const size_t end   = std::min(begin + n_land, end_all);
        if (!sr_read(fd_direct >= 0 ? fd_direct : fd, base, begin, GGML_PAD(end - begin, align), end - begin)) {
            throw std::runtime_error("failed to read " + path);
        }
        while (i < tensors.size()) {
            ggml_tensor * t = tensors[i].first;
            const size_t at = tensors[i].second + done;
            if (at >= end) {
                break;
            }
            const size_t n = std::min(end - at, ggml_nbytes(t) - done);
            ggml_backend_tensor_set(t, base + (at - begin), done, n);
            done += n;
            if (done < ggml_nbytes(t)) {
                break;
            }
            done = 0;
            i++;
        }
    }
}
