#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-helper-common.h"

#include "llama.h"

#include <string>
#include <vector>

namespace {

// the picture model reads the prompt as the text model sees it after its last layer, without the rows of the system message
struct gen_image_encoder {
    mtmd_context  * ctx;
    llama_context * lctx;
    llama_seq_id    seq_id;

    int n_embd;
    int n_skip = 0;             // rows of the system message still to come
    std::vector<float>   rows;
    std::vector<int32_t> slots; // for each row: 0 = text, i = a row of the i-th picture
    int n_images = 0;

    gen_image_encoder(mtmd_context * ctx, llama_context * lctx, llama_seq_id seq_id)
            : ctx(ctx), lctx(lctx), seq_id(seq_id), n_embd(llama_model_n_embd(llama_get_model(lctx))) {
        clear();
        llama_set_embeddings_nextn(lctx, true, false);
    }
    ~gen_image_encoder() {
        llama_set_embeddings_nextn(lctx, false, false);
        clear();
    }
    void clear() {
        llama_memory_seq_rm(llama_get_memory(lctx), seq_id, -1, -1);
    }

    // appends the rows of the last call
    bool take(int n, int slot) {
        for (int i = 0; i < n; i++) {
            if (n_skip > 0) {
                n_skip--;
                continue;
            }
            const float * row = llama_get_embeddings_nextn_ith(lctx, i);
            if (!row) {
                LOG_ERR("%s: the text model did not hand out its hidden states\n", __func__);
                return false;
            }
            rows.insert(rows.end(), row, row + n_embd);
            slots.push_back(slot);
        }
        return true;
    }

    bool eval_text(const mtmd_input_chunk * chunk, llama_pos & n_past) {
        const int n_batch = (int) llama_n_batch(lctx);
        size_t n_tokens = 0;
        const llama_token * tokens = mtmd_input_chunk_get_tokens_text(chunk, &n_tokens);
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        for (size_t i = 0; i < n_tokens;) {
            llama_batch_ext_clear(batch.get());
            int n = 0;
            for (; i < n_tokens && n < n_batch; i++, n++) {
                const int32_t idx = llama_batch_ext_add_token(batch.get(), seq_id, tokens[i]);
                GGML_ASSERT(idx >= 0);
                const llama_pos pos = n_past++;
                llama_batch_ext_set_pos(batch.get(), idx, &pos);
            }
            if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0 || !take(n, 0)) {
                return false;
            }
        }
        return true;
    }

    bool eval_image(const mtmd_input_chunk * chunk, llama_pos & n_past) {
        n_images++;
        mtmd::batch_ptr batch(mtmd_batch_init(ctx));
        if (mtmd_batch_add_chunk(batch.get(), chunk) != 0 || mtmd_batch_encode(batch.get()) != 0) {
            return false;
        }
        auto take_range = [](int32_t, int32_t n, void * user_data) -> int32_t {
            auto * enc = (gen_image_encoder *) user_data;
            return enc->take(n, enc->n_images) ? 0 : 1;
        };
        return mtmd_helper_decode_batch_chunk(ctx, lctx, chunk, batch.get(), n_past, seq_id, (int32_t) llama_n_batch(lctx), &n_past, take_range, this) == 0;
    }

    bool eval(const mtmd_input_chunk * chunk, llama_pos & n_past) {
        const bool ok = mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT ? eval_text(chunk, n_past) : eval_image(chunk, n_past);
        if (!ok) {
            LOG_ERR("%s: the text model failed on the prompt\n", __func__);
        }
        return ok;
    }
};

} // namespace

int32_t mtmd_helper_gen_image(mtmd_context * ctx, llama_context * lctx, llama_seq_id seq_id,
                              const mtmd_helper_gen_image_input * input, const mtmd_gen_image_params * params, unsigned char * rgba) {
    if (input->n_images > 0 && !mtmd_support_vision(ctx)) {
        LOG_ERR("%s: editing a picture needs a vision encoder in the mmproj\n", __func__);
        return 1;
    }
    std::vector<mtmd::bitmap> images;
    std::vector<const mtmd_bitmap *> image_ptrs;
    for (size_t i = 0; i < input->n_images; i++) {
        images.emplace_back(mtmd_gen_image_fit(input->images[i], params->width, params->height));
        if (!images.back().ptr) {
            LOG_ERR("%s: input picture %zu cannot be used\n", __func__, i + 1);
            return 1;
        }
        image_ptrs.push_back(images.back().ptr.get());
    }

    const std::string system = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
    std::string head = system + "<|im_start|>user\n";
    for (size_t i = 0; i < images.size(); i++) {
        // the vision tokens around the picture come with the marker
        head += (i == 0 ? "<image" : " <image") + std::to_string(i + 1) + ">" + mtmd_default_marker();
    }
    auto tokenize = [&](const std::string & text, bool with_images, mtmd::input_chunks & chunks) {
        const mtmd_input_text inp = { text.c_str(), text.size(), /* add_special */ false, /* parse_special */ true };
        chunks.ptr.reset(mtmd_input_chunks_init());
        return mtmd_tokenize(ctx, chunks.ptr.get(), &inp, image_ptrs.data(), with_images ? image_ptrs.size() : 0) == 0 && chunks.size() > 0;
    };
    auto prompt_chunks = [&](const char * prompt, mtmd::input_chunks & chunks) {
        const std::string text = prompt && prompt[0] ? prompt : " ";
        return tokenize(head + text + "<|im_end|>\n<|im_start|>assistant\n", true, chunks);
    };
    const bool guided = params->cfg_scale != 1.0f;
    mtmd::input_chunks chunks_system, chunks, chunks_neg;
    if (!tokenize(system, false, chunks_system) || !prompt_chunks(input->prompt, chunks) || (guided && !prompt_chunks(input->negative_prompt, chunks_neg))) {
        LOG_ERR("%s: failed to tokenize the prompt\n", __func__);
        return 1;
    }
    for (const auto * c : { &chunks, &chunks_neg }) {
        size_t n_tokens = 0;
        for (size_t i = 0; c->ptr && i < c->size(); i++) {
            n_tokens += mtmd_input_chunk_get_n_tokens((*c)[i]);
        }
        if (n_tokens > llama_n_ctx_seq(lctx)) {
            LOG_ERR("%s: the prompt has %zu tokens, the context holds %u\n", __func__, n_tokens, llama_n_ctx_seq(lctx));
            return 1;
        }
    }

    std::vector<float>   text, text_neg;
    std::vector<int32_t> slots;
    {
        gen_image_encoder enc(ctx, lctx, seq_id);
        enc.n_skip = (int) mtmd_input_chunk_get_n_tokens(chunks_system[0]);
        // both prompts begin with the same pictures and differ in the last text only
        llama_pos n_past = 0;
        for (size_t i = 0; i + 1 < chunks.size(); i++) {
            if (!enc.eval(chunks[i], n_past)) {
                return 2;
            }
        }
        slots = enc.slots;
        const size_t n_shared = enc.rows.size();
        const int    n_skip   = enc.n_skip;
        llama_pos n_end = n_past;
        if (!enc.eval(chunks[chunks.size() - 1], n_end)) {
            return 2;
        }
        text = enc.rows;
        if (guided) {
            llama_memory_seq_rm(llama_get_memory(lctx), seq_id, n_past, -1);
            enc.rows.resize(n_shared);
            enc.n_skip = n_skip;
            if (!enc.eval(chunks_neg[chunks_neg.size() - 1], n_past)) {
                return 2;
            }
            text_neg = std::move(enc.rows);
        }
    }
    const size_t n_embd = llama_model_n_embd(llama_get_model(lctx));
    const mtmd_gen_image_input inp = {
        /*.text       =*/ text.data(),
        /*.n_text     =*/ text.size() / n_embd,
        /*.text_neg   =*/ text_neg.data(),
        /*.n_text_neg =*/ text_neg.size() / n_embd,
        /*.images     =*/ image_ptrs.data(),
        /*.n_images   =*/ image_ptrs.size(),
        /*.slots      =*/ slots.data(),
        /*.n_slots    =*/ slots.size(),
    };
    return mtmd_gen_image(ctx, params, &inp, rgba);
}
