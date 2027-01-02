#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-helper-common.h"
#include "gen-music-text-fork.h"

#include "llama.h"

#include <algorithm>
#include <cctype>
#include <numeric>
#include <string>
#include <vector>

LLAMA_API bool llama_embeddings_nextn_fork(const llama_context * ctx); // src/llama-context.cpp (no header edit)
LLAMA_API bool llama_embeddings_layer_inp_fork(const llama_context * ctx, uint32_t lid);
LLAMA_API void llama_kv_hide_from_fork(llama_memory_t mem, llama_pos from, llama_pos turned_as = -1); // src/llama-kv-cache.cpp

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
    const bool was_on; // since the start (mtmd_helper_gen_image_settle)

    gen_image_encoder(mtmd_context * ctx, llama_context * lctx, llama_seq_id seq_id)
            : ctx(ctx), lctx(lctx), seq_id(seq_id), n_embd(llama_model_n_embd(llama_get_model(lctx))), was_on(llama_embeddings_nextn_fork(lctx)) {
        clear();
        if (!was_on) {
            llama_set_embeddings_nextn(lctx, true, false);
        }
    }
    ~gen_image_encoder() {
        if (!was_on) {
            llama_set_embeddings_nextn(lctx, false, false);
        }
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

// the prompt of a video model: the output of an encoder-only text model
bool encode_video_prompt(llama_context * lctx, const char * prompt, std::vector<float> & rows) {
    static constexpr int n_max = 512; // the model was made with prompts cut to this length
    std::string text;
    for (const char * c = prompt ? prompt : ""; *c; c++) {
        // each run of white space becomes one space, none at the ends
        if (!std::isspace((unsigned char) *c)) {
            text += *c;
        } else if (!text.empty() && text.back() != ' ') {
            text += ' ';
        }
    }
    if (!text.empty() && text.back() == ' ') {
        text.pop_back();
    }
    const llama_model * model = llama_get_model(lctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(text.size() + 2);
    const int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), tokens.data(), (int32_t) tokens.size(), /* add_special */ true, /* parse_special */ false);
    if (n <= 0) {
        LOG_ERR("%s: failed to tokenize the prompt\n", __func__);
        return false;
    }
    tokens.resize(n);
    if (n > n_max) {
        LOG_WRN("%s: the prompt has %d tokens, the model reads the first %d\n", __func__, n, n_max);
        tokens.resize(n_max);
        tokens.back() = llama_vocab_eos(vocab);
    }
    if (llama_encode(lctx, llama_batch_get_one(tokens.data(), (int32_t) tokens.size())) != 0) {
        LOG_ERR("%s: the text model failed on the prompt\n", __func__);
        return false;
    }
    const int n_embd = llama_model_n_embd(model);
    for (size_t i = 0; i < tokens.size(); i++) {
        const float * row = llama_get_embeddings_ith(lctx, (int32_t) i);
        if (!row) {
            LOG_ERR("%s: the text model did not hand out its output, embeddings must be on\n", __func__);
            return false;
        }
        rows.insert(rows.end(), row, row + n_embd);
    }
    return true;
}

// A prompt whose rows hold the inputs of several layers of the text model behind each other
struct layers_recipe {
    std::string      head, tail; // around the prompt
    bool             with_head;  // its rows belong to the result
    bool             with_start; // the first token of the text model's own texts goes in front
    size_t           n_least;    // rows: those behind the prompt are padding that sees the prompt, which the model reads
    std::vector<int> layers;
    const char *     needs;
    size_t           n_step    = 1;  // rows: a multiple of it, filled up in the same way
    llama_pos        pad_place = -1; // the padding turns as if it all stood there. -1: each row at its own place
    bool             with_end  = false; // the last layer it names is what comes out of the text model
    size_t           n_filled  = 1;  // rows: a multiple of it, filled up with zeros, which the text model does not see
    bool             apart     = false; // no token reaches over the borders of the prompt
};

const layers_recipe & recipe_of(const mtmd_context * ctx) {
    const int n_layers = mtmd_gen_image_reads_layers(ctx);
    // the text around the prompt as the model learned it: "The reference material of this request follows. ... Read the User Prompt below together with it."
    static const layers_recipe magi = {
        "<|im_start|>user\n以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\naudio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n请结合参考素材理解后面的 User Prompt。\n\nUser Prompt:",
        "<|im_end|>\n", false, false, 0, { 62 }, "MAGI 2 reads what comes out of the first 62 layers of Qwen3.5 27B", 1, -1, false, 1, true };
    if (mtmd_gen_image_is_magi(ctx)) { return magi; }
    static const layers_recipe told = {
        "<|im_start|>system\n\n    Summarize human motion only from the user text for representation: action categories, key body-part movements, order/transitions, trajectory/direction, posture; include style/emotion/speed only if present. "
        "Explicitly capture laterality (left/right) when mentioned; do not guess. If multiple actions are described, indicate the count of distinct actions (e.g., actions=3) and their order. Do not invent missing info. "
        "Keep one concise paragraph.\n<|im_end|>\n<|im_start|>user", "<|im_end|>\n", false, false, 0, { 36 }, "HY-Motion reads Qwen3 8B", 1, -1, true };
    if (mtmd_gen_object_told(ctx)) { return told; }
    static const layers_recipe z_image = { "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n", true, false, 0, { 35 }, "Z-Image reads Qwen3 4B", 1, -1, false, 32 };
    static const layers_recipe moss = { "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n", true, false, 0, { 32 }, "MOSS-Image reads Qwen3.5 9B", 1, -1, true };
    if (n_layers == 1 && !mtmd_support_gen_video(ctx)) {
        return mtmd_gen_image_n_embd(ctx) == 4096 ? moss : z_image; // the width of their text models
    }
    static const layers_recipe flux = { "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true, false, 512, { 9, 18, 27 }, "FLUX.2 klein 4B reads Qwen3 4B" };
    static const layers_recipe krea = {
        "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n",
        "<|im_end|>\n<|im_start|>assistant\n", false, false, 0, { 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35 }, "Krea 2 reads Qwen3-VL 4B" };
    static const layers_recipe ltx = [] {
        layers_recipe res = { "", "", true, true, 0, std::vector<int>(49), "LTX 2.3 reads Gemma 3 12B" };
        std::iota(res.layers.begin(), res.layers.end(), 0); // the last one is what comes out of the text model
        return res;
    }();
    static const layers_recipe h3 = { "", "", true, false, 0, { 50 }, "MiniMax H3 reads what comes out of the first 50 layers of Qwen3-VL 32B" };
    static const layers_recipe flux3 = {
        "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n", true, false, 0, { 4, 8, 12, 16, 20, 24, 28, 32 }, "FLUX.3 klein reads Qwen3-VL 4B", 80, 1 };
    static const layers_recipe ideogram = {
        "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n", true, false, 0, { 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36 }, "Ideogram 4.6 reads Qwen3-VL 8B", 1, -1, true };
    static const layers_recipe ace = { "", "", true, false, 0, { 0, 28 }, "ACE-Step 1.5 reads Qwen3 Embedding 0.6B", 1, -1, true };
    for (const auto * r : { &flux, &flux3, &krea, &ideogram, &ltx, &h3, &ace }) {
        if (n_layers == (int) r->layers.size()) {
            return *r;
        }
    }
    GGML_ABORT("a picture model that reads %d layers of its text model", n_layers);
}

bool encode_prompt_layers(llama_context * lctx, llama_seq_id seq_id, const layers_recipe & recipe, const char * prompt, std::vector<float> & rows) {
    const llama_model * model  = llama_get_model(lctx);
    const llama_vocab * vocab  = llama_model_get_vocab(model);
    const size_t        n_embd = llama_model_n_embd(model), n_layers = recipe.layers.size();
    if (llama_model_n_layer(model) < recipe.layers.back() + (recipe.with_start || recipe.with_end || recipe.layers.size() == 1 ? 0 : 1)) { // those models may read what comes out of the last one
        LOG_ERR("%s: the text model has %d layers, %s\n", __func__, llama_model_n_layer(model), recipe.needs);
        return false;
    }
    auto tokenize = [&](const std::string & text, bool special) {
        std::vector<llama_token> res(text.size() + 2);
        res.resize(std::max(0, llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), res.data(), (int32_t) res.size(), /* add_special */ recipe.with_start, special)));
        return res;
    };
    std::vector<llama_token> tokens = recipe.apart ? std::vector<llama_token>() : tokenize(recipe.head + (prompt ? prompt : "") + recipe.tail, !recipe.with_start);
    size_t n_head = 0;
    if (recipe.apart) {
        for (const auto & [text, special] : { std::pair<std::string, bool>{ recipe.head, true }, { "\n", true }, { prompt ? prompt : "", false }, { recipe.tail, true } }) {
            if (text == "\n") { n_head = tokens.size() + 1; }
            const auto part = tokenize(text, special);
            tokens.insert(tokens.end(), part.begin(), part.end());
        }
    }
    const auto pad = recipe.n_least > 0 || recipe.n_step > 1 ? tokenize("<|endoftext|>", true) : std::vector<llama_token>(1);
    if (tokens.empty() || pad.size() != 1) {
        LOG_ERR("%s: failed to tokenize the prompt, %s\n", __func__, recipe.needs);
        return false;
    }
    const size_t n_prompt = tokens.size();
    tokens.resize((std::max(n_prompt, recipe.n_least) + recipe.n_step - 1) / recipe.n_step * recipe.n_step, pad[0]);
    const size_t n_skip = recipe.with_head ? 0 : recipe.apart ? n_head : tokenize(recipe.head, true).size();
    if (tokens.size() > llama_n_ctx_seq(lctx)) {
        LOG_ERR("%s: the prompt has %zu tokens with its padding, the context holds %u\n", __func__, tokens.size(), llama_n_ctx_seq(lctx));
        return false;
    }
    for (int il : recipe.layers) { // they stay on: each change reserves the work memory anew
        if (!llama_embeddings_layer_inp_fork(lctx, il)) {
            llama_set_embeddings_layer_inp(lctx, il, true);
        }
    }
    llama_memory_t mem = llama_get_memory(lctx);
    llama_memory_seq_rm(mem, seq_id, -1, -1);
    llama_kv_hide_from_fork(mem, (llama_pos) n_prompt, recipe.pad_place);
    bool ok = true;
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
    rows.resize(tokens.size() * n_embd * n_layers);
    for (size_t i = 0; ok && i < tokens.size();) {
        const size_t n = std::min<size_t>(tokens.size() - i, llama_n_batch(lctx));
        llama_batch_ext_clear(batch.get());
        for (size_t k = i; k < i + n; k++) {
            const llama_pos pos = (llama_pos) k;
            llama_batch_ext_set_pos(batch.get(), llama_batch_ext_add_token(batch.get(), seq_id, tokens[k]), &pos);
        }
        ok = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        for (size_t l = 0; ok && l < n_layers; l++) {
            const float * from = llama_get_embeddings_layer_inp(lctx, recipe.layers[l]);
            for (size_t k = 0; k < n; k++) {
                std::copy_n(from + k * n_embd, n_embd, rows.begin() + ((i + k) * n_layers + l) * n_embd);
            }
        }
        i += n;
    }
    rows.erase(rows.begin(), rows.begin() + n_skip * n_embd * n_layers);
    rows.resize((tokens.size() - n_skip + recipe.n_filled - 1) / recipe.n_filled * recipe.n_filled * n_embd * n_layers, 0.0f);
    llama_kv_hide_from_fork(mem, -1);
    llama_memory_seq_rm(mem, seq_id, -1, -1);
    if (!ok) {
        LOG_ERR("%s: the text model failed on the prompt\n", __func__);
    }
    return ok;
}

} // namespace

bool mtmd_helper_gen_image_settle(mtmd_context * ctx, llama_context * lctx, llama_seq_id seq_id, const mtmd_gen_image_params * params) {
    // one word through the text encoder: its work memory has its last size and its kernels are loaded before the picture model takes all the room that is left.
    // Its hidden states stay on: switching them in each request reserved that memory anew, when none was left (Qwen-Image-2.1)
    bool ok = false;
    if (mtmd_gen_image_has_text_encoder(ctx)) {
        ok = true; // no text model
    } else if (mtmd_gen_image_reads_layers(ctx) > 0) {
        std::vector<float> rows;
        ok = encode_prompt_layers(lctx, seq_id, recipe_of(ctx), "a", rows);
    } else if (mtmd_support_gen_video(ctx)) {
        std::vector<float> rows;
        ok = encode_video_prompt(lctx, "a", rows);
    } else {
        llama_set_embeddings_nextn(lctx, true, false);
        const mtmd_input_text word = { "a", 1, /* add_special */ false, /* parse_special */ true };
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        llama_pos n_past = 0;
        ok = mtmd_tokenize(ctx, chunks.ptr.get(), &word, nullptr, 0) == 0 && chunks.size() > 0 && gen_image_encoder(ctx, lctx, seq_id).eval(chunks[0], n_past);
    }
    return ok && !mtmd_gen_object_told(ctx) && mtmd_gen_image_settle(ctx, params); // suspect: the network that reads a sentence comes onto the card in each request
}

int32_t mtmd_helper_gen_object_tell(mtmd_context * ctx, llama_context * lctx, llama_seq_id seq_id, const mtmd_helper_gen_image_input * input, const mtmd_gen_image_params * params, const char * path) {
    const size_t n = mtmd_gen_image_n_embd(ctx);
    if (!lctx || !mtmd_gen_object_told(ctx) || (size_t) llama_model_n_embd(llama_get_model(lctx)) != n) {
        LOG_ERR("%s: %s, rows of %zu values\n", __func__, recipe_of(ctx).needs, n);
        return 1;
    }
    std::vector<float> rows;
    if (!encode_prompt_layers(lctx, seq_id, recipe_of(ctx), input->prompt, rows)) { return 2; }
    if (input->encoded) { input->encoded(input->encoded_user_data); }
    return mtmd_gen_object_tell(ctx, params, input->prompt, rows.data(), rows.size() / n, path);
}

int32_t mtmd_helper_gen_image(mtmd_context * ctx, llama_context * lctx, llama_seq_id seq_id,
                              const mtmd_helper_gen_image_input * input, const mtmd_gen_image_params * params, unsigned char * rgba) {
    const bool is_video = mtmd_support_gen_video(ctx);
    const int  n_layers = mtmd_gen_image_reads_layers(ctx);
    const bool own_text = mtmd_gen_image_has_text_encoder(ctx); // lctx is not read then
    if (const int n = own_text ? 0 : llama_model_n_embd(llama_get_model(lctx)) * std::max(n_layers, 1); !own_text && n != mtmd_gen_image_n_embd(ctx)) {
        LOG_ERR("%s: the text encoder gives rows of %d values, the picture model reads %d: a wrong mmproj\n", __func__, n, mtmd_gen_image_n_embd(ctx));
        return 1;
    }
    if (input->n_images > 0 && !mtmd_gen_image_takes_refs(ctx) && (is_video || n_layers > 0 || own_text || !mtmd_support_vision(ctx))) {
        LOG_ERR("%s: %s\n", __func__, is_video ? "a video model cannot edit pictures, it takes a first frame" :
                                       n_layers > 0 || own_text ? "editing pictures with FLUX.3, Krea 2, Z-Image, MOSS-Image and Stable Diffusion is not supported yet, it takes a picture to start from" : "editing a picture needs a vision encoder in the mmproj");
        return 1;
    }
    std::vector<mtmd::bitmap> images;
    std::vector<const mtmd_bitmap *> image_ptrs;
    for (size_t i = 0; i < input->n_images; i++) {
        images.emplace_back(mtmd_gen_image_fit(input->images[i], params->width, params->height, false));
        if (!images.back().ptr) {
            LOG_ERR("%s: input picture %zu cannot be used\n", __func__, i + 1);
            return 1;
        }
        image_ptrs.push_back(images.back().ptr.get());
    }

    mtmd::bitmap init;
    if (input->init_image) {
        init.ptr.reset(mtmd_gen_image_fit(input->init_image, params->width, params->height, true));
        if (!init.ptr) {
            LOG_ERR("%s: the picture to start from cannot be used\n", __func__);
            return 1;
        }
    }

    mtmd::bitmap end;
    if (input->end_image) {
        end.ptr.reset(mtmd_gen_image_fit(input->end_image, params->width, params->height, true));
        if (!end.ptr) {
            LOG_ERR("%s: the last frame cannot be used\n", __func__);
            return 1;
        }
    }

    const bool guided = mtmd_gen_image_cfg_scale(ctx, params) != 1.0f;
    if (!guided && input->negative_prompt && input->negative_prompt[0]) {
        LOG_WRN("%s: the negative prompt has no effect with a guidance scale of 1\n", __func__);
    }
    if (own_text) {
        mtmd_gen_image_input inp = {};
        inp.init_image = init.ptr.get();
        inp.mask       = input->mask;
        inp.n_text     = mtmd_gen_image_encode_text(ctx, input->prompt, false, params->width, params->height, &inp.text);
        inp.n_text_neg = guided ? mtmd_gen_image_encode_text(ctx, input->negative_prompt, true, params->width, params->height, &inp.text_neg) : 0;
        if (inp.n_text == 0 || (guided && inp.n_text_neg == 0)) {
            return 2;
        }
        if (input->encoded) {
            input->encoded(input->encoded_user_data);
        }
        return mtmd_gen_image(ctx, params, &inp, rgba);
    }
    if (n_layers > 0) {
        layers_recipe recipe = recipe_of(ctx);
        if (!image_ptrs.empty() && mtmd_gen_image_is_ideogram(ctx)) { recipe.tail = "<|im_end|>\n"; } // with given pictures it learned the prompt without the start of an answer
        std::vector<float> text, text_neg;
        if (mtmd_support_gen_music(ctx)) {
            const auto texts = music_texts_of(input->prompt ? input->prompt : "", (int) (params->n_frames / 12.5));
            std::vector<float> lyrics;
            if (!encode_prompt_layers(lctx, seq_id, recipe, texts.about.c_str(), text) || !encode_prompt_layers(lctx, seq_id, recipe, texts.lyrics.c_str(), lyrics)) {
                return 2;
            }
            const size_t n = mtmd_gen_image_n_embd(ctx);
            std::vector<int32_t> slots(text.size() / n, 0); // 1 = a row of the lyrics
            text.insert(text.end(), lyrics.begin(), lyrics.end());
            slots.resize(text.size() / n, 1);
            const mtmd_gen_image_input inp = {
                text.data(), slots.size(), nullptr, 0, init.ptr.get(), /* images */ nullptr, 0, slots.data(), slots.size(), input->mask,
            };
            if (input->encoded) {
                input->encoded(input->encoded_user_data);
            }
            return mtmd_gen_image(ctx, params, &inp, rgba);
        }
        if (!encode_prompt_layers(lctx, seq_id, recipe, input->prompt, text) || (guided && !encode_prompt_layers(lctx, seq_id, recipe, input->negative_prompt, text_neg))) {
            return 2;
        }
        const size_t n = mtmd_gen_image_n_embd(ctx);
        const mtmd_gen_image_input inp = {
            text.data(), text.size() / n, text_neg.data(), text_neg.size() / n, init.ptr.get(), image_ptrs.data(), image_ptrs.size(), /* slots */ nullptr, 0, input->mask, end.ptr.get(),
        };
        if (input->encoded) {
            input->encoded(input->encoded_user_data);
        }
        return mtmd_gen_image(ctx, params, &inp, rgba);
    }
    if (is_video) {
        // what the authors of Wan steer away from: gaudy colors, overexposure, still pictures, subtitles, low quality, deformed bodies, walking backwards
        static const char * negative_default = u8"色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
            u8"丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走";
        std::vector<float> text, text_neg;
        if (!encode_video_prompt(lctx, input->prompt, text) ||
                (guided && !encode_video_prompt(lctx, input->negative_prompt ? input->negative_prompt : negative_default, text_neg))) {
            return 2;
        }
        const size_t n_embd = llama_model_n_embd(llama_get_model(lctx));
        const mtmd_gen_image_input inp = {
            text.data(), text.size() / n_embd, text_neg.data(), text_neg.size() / n_embd, init.ptr.get(), /* images */ nullptr, 0, /* slots */ nullptr, 0, input->mask, end.ptr.get(),
        };
        if (input->encoded) {
            input->encoded(input->encoded_user_data);
        }
        return mtmd_gen_image(ctx, params, &inp, rgba);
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
        /*.init_image =*/ init.ptr.get(),
        /*.images     =*/ image_ptrs.data(),
        /*.n_images   =*/ image_ptrs.size(),
        /*.slots      =*/ slots.data(),
        /*.n_slots    =*/ slots.size(),
        /*.mask       =*/ input->mask,
    };
    if (input->encoded) {
        input->encoded(input->encoded_user_data);
    }
    return mtmd_gen_image(ctx, params, &inp, rgba);
}
