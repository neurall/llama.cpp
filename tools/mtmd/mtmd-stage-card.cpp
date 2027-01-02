#include "mtmd-stage-card.h"

#include "../../ggml/src/ggml-read-fork.h"
#include "../../src/llama-layerlist-fork.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <set>
#include <stdexcept>

static void forget_places(ggml_context * ctx) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        t->buffer = nullptr;
        t->data   = nullptr;
    }
}

// src/llama-moecache-fork.cpp (no header edit)
LLAMA_API size_t llama_layer_pool_room_fork(ggml_backend_dev_t dev);
LLAMA_API size_t llama_layer_pool_need_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev, size_t graph, size_t cap);
extern "C" GGML_API void ggml_backend_sched_reserve_size_placed_fork(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes);
LLAMA_API bool   llama_layer_pool_lay_fork(const llama_layer_list_fork & ll, size_t front);
LLAMA_API size_t llama_layer_pool_front_fork(ggml_backend_dev_t dev);
LLAMA_API void   llama_layer_pool_lift_fork(void);
LLAMA_API void   llama_layer_pool_close_fork(void);

bool mtmd_stage_card::layered() const {
    return !on_cpu && (is_laid || (ggml_backend_dev_type(device()) == GGML_BACKEND_DEVICE_TYPE_GPU && !mtmd_pool_on(device())));
}

void mtmd_stage_card::lift() {
    if (is_laid) {
        llama_layer_pool_lift_fork();
    }
    is_laid = false;
}

void mtmd_stage_card::close() {
    if (has_pool) {
        llama_layer_pool_close_fork();
    }
    is_laid = has_pool = false;
}

// small weights first: they are on the card in any case, the large matrices of a stage that does not fit are copied when they are read
std::vector<ggml_tensor *> mtmd_stage_card::weights_of(const mtmd_model & model, const std::vector<std::string> & prefixes) const {
    std::vector<ggml_tensor *> res;
    for (const auto & [name, t] : model.cbx_tensors) {
        for (const auto & prefix : prefixes) {
            if (name.rfind(prefix, 0) == 0 && !ahead.count(t) && !model.is_rolling(name)) {
                res.push_back(t);
                break;
            }
        }
    }
    std::stable_sort(res.begin(), res.end(), [](const ggml_tensor * a, const ggml_tensor * b) { return ggml_nbytes(a) < ggml_nbytes(b); });
    return res;
}

bool mtmd_stage_card::plan(const std::vector<ggml_tensor *> & own, const std::vector<std::function<ggml_cgraph * ()>> & builds, mtmd_stage_layout & l, size_t & weights) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(device());
    const size_t align = ggml_backend_buft_get_alignment(buft);
    weights = 0;
    for (const ggml_tensor * t : own) {
        weights += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
    }
    const size_t kept     = parts.count("kept") ? bytes("kept") : 0;
    const size_t room     = llama_layer_pool_room_fork(device());
    const size_t work_ram = measure(builds);
    // the same as if all weights were on the card
    std::vector<std::pair<ggml_backend_buffer_t, void *>> home;
    ggml_backend_buffer_ptr nowhere(ggml_backend_buft_alloc_buffer(buft, 0));
    for (ggml_tensor * t : own) {
        home.emplace_back(t->buffer, t->data);
        t->buffer = nowhere.get();
        t->data   = (void *) (uintptr_t) 4096;
    }
    const size_t work = measure(builds);
    for (size_t j = 0; j < own.size(); j++) {
        own[j]->buffer = home[j].first;
        own[j]->data   = home[j].second;
    }
    if (!mtmd_stage_lay(room, weights, kept, work, work_ram, l)) {
        LOG_INF("%s: %.1f MiB of state and %.1f MiB of work do not fit into the %.1f MiB of the card\n", __func__, kept / 1048576.0, work_ram / 1048576.0, room / 1048576.0);
        return false;
    }
    return true;
}

size_t mtmd_stage_card::waiting(const mtmd_model & model, const std::string & prefix) const {
    size_t res = 0;
    for (const auto & [name, t] : model.cbx_tensors) {
        res += ahead.count(t) && name.rfind(prefix, 0) == 0 ? ggml_nbytes(t) : 0;
    }
    return res;
}

size_t mtmd_stage_card::sent(const mtmd_model & model, const std::vector<std::vector<std::string>> & prefixes, size_t i, const std::vector<std::function<ggml_cgraph * ()>> & builds) {
    const auto own = weights_of(model, prefixes[i]);
    const size_t always = waiting(model, prefixes[i][0]);
    if (is_laid) {
        if (std::none_of(own.begin(), own.end(), [](const ggml_tensor * t) { return ggml_backend_buffer_is_host(t->buffer); })) {
            return always;
        }
        lift();
    }
    mtmd_stage_layout l;
    size_t weights = 0;
    if (!plan(own, builds, l, weights)) {
        return SIZE_MAX;
    }
    const size_t left = llama_layer_pool_room_fork(device()) - l.front;
    return always + (l.whole || weights <= left ? 0 : weights - left);
}

bool mtmd_stage_card::stands(const mtmd_model & model, const std::vector<std::string> & prefixes, const std::vector<std::function<ggml_cgraph * ()>> & builds) {
    const auto own = weights_of(model, prefixes);
    return is_laid && std::none_of(own.begin(), own.end(), [](const ggml_tensor * t) { return ggml_backend_buffer_is_host(t->buffer); }) &&
        (builds.empty() || (parts.count("kept") ? bytes("kept") : 0) + measure(builds) <= front);
}

bool mtmd_stage_card::lay(const mtmd_model & model, const std::vector<std::vector<std::string>> & prefixes, size_t i,
        const std::vector<std::function<ggml_cgraph * ()>> & builds, bool & whole) {
    const auto own = weights_of(model, prefixes[i]);
    const size_t kept = parts.count("kept") ? bytes("kept") : 0;

    // the matrices that the stage multiplies with a few rows only (a time embedding), however large they are themselves
    std::set<const ggml_tensor *> few;
    for (const auto & build : builds) {
        ggml_cgraph * gf = build();
        for (int n = 0; n < ggml_graph_n_nodes(gf); n++) {
            const ggml_tensor * op = ggml_graph_node(gf, n);
            if (op->op == GGML_OP_MUL_MAT && ggml_nrows(op->src[1]) < 32) { few.insert(op->src[0]->view_src ? op->src[0]->view_src : op->src[0]); }
        }
    }
    bool small_here = true; // one of these, or a weight of a few rows, in RAM would take its operation to the CPU
    auto look = [&]() {
        whole = small_here = true;
        for (const ggml_tensor * t : own) {
            if (ggml_backend_buffer_is_host(t->buffer)) {
                whole      = false;
                small_here = small_here && std::max(t->ne[1], t->ne[3]) >= 32 && !few.count(t);
            }
        }
    };
    if (is_laid) {
        look();
        if ((whole || (laid_for == i && small_here)) && kept + measure(builds) <= front) {
            return true;
        }
        lift();
    }

    const size_t room = llama_layer_pool_room_fork(device());
    mtmd_stage_layout l;
    size_t weights = 0;
    if (!plan(own, builds, l, weights)) {
        return false;
    }

    llama_layer_list_fork list;
    list.owner     = &model;
    list.devs      = { device() };
    list.layer_dev.assign(prefixes.size(), device()); // a stage is a layer of the list
    list.n_layer   = (int) prefixes.size();
    list.ram_fixed = true;
    size_t left = room > l.front + weights ? room - l.front - weights : 0;
    for (size_t j = 0; j < prefixes.size(); j++) {
        auto next = weights_of(model, prefixes[(i + j) % prefixes.size()]);
        std::stable_partition(next.begin(), next.end(), [&](const ggml_tensor * t) { return few.count(t) > 0; }); // what comes first has a place first
        if (j > 0) { // a part of another stage would be sent for nothing: that stage lays its weights out again unless it finds all of them
            size_t bytes = 0;
            for (const ggml_tensor * t : next) {
                bytes += ggml_backend_buft_get_alloc_size(ggml_backend_dev_buffer_type(device()), t);
            }
            if (bytes > left) {
                continue;
            }
            left -= bytes;
        }
        for (ggml_tensor * t : next) {
            const auto it = model.drive_offsets.find(t->name);
            const bool on_drive = it != model.drive_offsets.end();
            size_t offset = on_drive ? it->second : 0;
            const int fd  = on_drive ? model.drive_fd(offset) : -1;
            list.add(t, (int) j, fd, offset);
        }
    }

    // the blocks of the pool and the scratch memory of the operations are known only when it stands: again with what was missing then
    for (int n = 0; n < 3 && l.front <= room; n++) {
        if (!llama_layer_pool_lay_fork(list, l.front)) {
            return false;
        }
        is_laid = has_pool = true;
        laid_for = i;
        front    = llama_layer_pool_front_fork(device()); // what the weights leave free, at least l.front
        look();
        if (!small_here) {
            break;
        }
        const size_t need = kept + measure(builds);
        if (need <= front) {
            return true;
        }
        l.front = need;
    }
    lift();
    return false;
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
            if (!model.drive_offsets.count(key)) {
                GGML_ASSERT(ggml_backend_buffer_is_host(src->buffer)); // with a pool the weights wait in pinned memory
                ggml_backend_tensor_set(t, src->data, 0, ggml_nbytes(t));
            } else {
                from_drive.emplace_back(t, model.drive_offsets.at(key));
            }
        }
        if (!from_drive.empty()) {
            model.parts->read(from_drive, device());
        }
    };
}

size_t mtmd_stage_card::bytes(const std::string & name) const {
    ggml_context * ctx = parts.at(name).ctx.get();
    const ggml_tensor * t0 = ggml_get_first_tensor(ctx);
    if (name == "kept" && t0 && t0->buffer && ggml_backend_buffer_is_host(t0->buffer)) {
        return 0; // the state lies in RAM
    }
    return mtmd_pool_hold::bytes(device(), ctx);
}

size_t mtmd_stage_card::measure(const std::vector<std::function<ggml_cgraph * ()>> & builds) {
    const size_t room = llama_layer_pool_room_fork(device()), kept = parts.count("kept") ? bytes("kept") : 0;
    return measure_up_to(builds, room > kept ? room - kept : 0);
}

size_t mtmd_stage_card::measure_up_to(const std::vector<std::function<ggml_cgraph * ()>> & builds, size_t cap) {
    std::vector<std::unique_ptr<mtmd_no_place>> no_places;
    for (auto & [name, part] : parts) {
        no_places.push_back(std::make_unique<mtmd_no_place>(ggml_backend_dev_buffer_type(device()), part.ctx.get()));
    }
    ggml_backend_sched_t sched = backends.sched.get();
    std::vector<size_t> sizes(ggml_backend_sched_get_n_backends(sched), 0);
    size_t res = 0;
    for (const auto & build : builds) {
        ggml_backend_sched_reset(sched);
        ggml_backend_sched_reserve_size_placed_fork(sched, build(), sizes.data());
        res = std::max(res, llama_layer_pool_need_fork(sched, device(), sizes[0], cap));
    }
    ggml_backend_sched_reset(sched);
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
        p.buf.reset(ggml_backend_alloc_ctx_tensors(ctx, on_cpu ? backends.backend_cpu : backends.backend));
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
    struct piece { ggml_tensor * t; size_t at, from, n; }; // at: in the file, from: in the tensor
    std::vector<piece> pieces;
    for (const auto & [t, offset] : tensors) {
        // in RAM on the file's own grid (ggml_backend_set_alloc_phase_fn_fork): its whole sectors go straight into place, only the edges land first
        size_t head = 0, body = 0;
        if (fd_direct >= 0 && t->buffer && ggml_backend_buffer_is_host(t->buffer) && ((uintptr_t) t->data - offset) % align == 0) {
            sr_inner_range(offset, ggml_nbytes(t), align, &head, &body);
        }
        if (body > 0 && !sr_read(fd_direct, (char *) t->data + head, offset + head, body, body)) {
            throw std::runtime_error("failed to read " + path);
        }
        const size_t tail = body > 0 ? head + body : 0;
        if (body > 0 && head > 0) {
            pieces.push_back({ t, offset, 0, head });
        }
        if (tail < ggml_nbytes(t)) {
            pieces.push_back({ t, offset + tail, tail, ggml_nbytes(t) - tail });
        }
    }
    size_t i = 0;       // the first piece that is not complete
    size_t done = 0;    // of it
    while (i < pieces.size()) {
        const size_t begin = (pieces[i].at + done) / align * align;
        size_t end = pieces[i].at + pieces[i].n;
        for (size_t j = i + 1; j < pieces.size() && pieces[j].at <= end + align; j++) {
            end = pieces[j].at + pieces[j].n; // what lies between was read already
        }
        end = std::min(begin + n_land, end);
        if (!sr_read(fd_direct >= 0 ? fd_direct : fd, base, begin, GGML_PAD(end - begin, align), end - begin)) {
            throw std::runtime_error("failed to read " + path);
        }
        while (i < pieces.size()) {
            const piece & p = pieces[i];
            const size_t at = p.at + done;
            if (at >= end) {
                break;
            }
            const size_t n = std::min(end - at, p.n - done);
            ggml_backend_tensor_set(p.t, base + (at - begin), p.from + done, n);
            done += n;
            if (done < p.n) {
                break;
            }
            done = 0;
            i++;
        }
    }
}

static std::unique_ptr<mtmd_ahead> g_ahead;

mtmd_ahead::~mtmd_ahead() {
    if (reading.valid()) {
        reading.wait(); // it writes into buf
    }
}

char * mtmd_ahead::place(size_t offset) const {
    const auto next = std::upper_bound(pieces.begin(), pieces.end(), offset, [](size_t o, const mtmd_parts::piece & p) { return o < p.at; });
    GGML_ASSERT(next != pieces.begin() && offset < (next - 1)->at + (next - 1)->size);
    return base + (next - 1)->to + (offset - (next - 1)->at);
}

LLAMA_API void llama_pins_media_fork(size_t bytes); // llama-moecache-fork.cpp
void mtmd_ahead_start(const std::string & path, size_t ram_free, size_t n_text) {
    auto a = std::make_unique<mtmd_ahead>();
    a->path = path;
    try {
        a->parts = std::make_shared<mtmd_parts>(mtmd_parts_open(path));
    } catch (const std::exception &) {
        return; // the load says it
    }
    size_t n_weights = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(a->parts->meta.get()); t; t = ggml_get_next_tensor(a->parts->meta.get(), t)) { n_weights += ggml_nbytes(t); }
    llama_pins_media_fork(std::min(n_weights, ram_free) + n_text); // shortcut: the program for one picture model; a server that loads one later has no such room, for weights beyond 100 GiB
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    a->pieces = a->parts->pieces();
    a->size   = a->pieces.empty() ? 0 : a->pieces.back().to + a->pieces.back().size;
    if (!buft || a->size == 0 || a->size > ram_free) {
        return;
    }
    std::vector<std::pair<ggml_tensor *, size_t>> all;
    a->ctx.reset(ggml_init({ ggml_tensor_overhead() * a->pieces.size(), nullptr, true }));
    for (const auto & p : a->pieces) {
        all.emplace_back(ggml_new_tensor_1d(a->ctx.get(), GGML_TYPE_I8, p.size), p.at);
    }
    auto placed = std::make_shared<std::promise<bool>>();
    a->placed  = placed->get_future().share();
    a->reading = std::async(std::launch::async, [a = a.get(), all, buft, dev, placed] {
        const int64_t t0 = ggml_time_us();
        a->buf.reset(ggml_backend_buft_alloc_buffer(buft, a->size + direct_align()));
        if (!a->buf) {
            placed->set_value(false);
            return;
        }
        char * base = (char *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(a->buf.get()), direct_align());
        for (size_t i = 0; i < all.size(); i++) {
            all[i].first->buffer = a->buf.get();
            all[i].first->data   = base + a->pieces[i].to;
        }
        a->base = base;
        placed->set_value(true);
        const int64_t t1 = ggml_time_us();
        a->parts->read(all, dev);
        LOG_INF("mtmd_ahead: %.1f MiB of weights: memory in %.2f s, read in %.2f s\n", a->size / 1048576.0, (t1 - t0) * 1e-6, (ggml_time_us() - t1) * 1e-6);
    }).share();
    g_ahead = std::move(a);
}

void mtmd_ahead_drop() { g_ahead.reset(); }

size_t mtmd_ahead_size(const std::string & path) {
    return g_ahead && g_ahead->path == path ? g_ahead->size : 0;
}

std::unique_ptr<mtmd_ahead> mtmd_ahead_take(const std::string & path) {
    if (!mtmd_ahead_size(path)) {
        return nullptr;
    }
    auto a = std::move(g_ahead);
    return a->placed.get() ? std::move(a) : nullptr;
}
