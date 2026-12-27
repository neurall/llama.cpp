#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-helper-common.h"

#include "llama.h"

#include <algorithm>
#include <string>
#include <vector>

// the picture model reads the prompt as the text model sees it after its last layer, without the rows of the system message
static bool gen_image_encode_prompt(llama_context * lctx, const std::string & text, std::vector<float> & rows) {
    const llama_model * model = llama_get_model(lctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    auto tokenize = [&](const std::string & s) {
        std::vector<llama_token> res(s.size() + 1);
        const int n = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), res.data(), (int32_t) res.size(), false, true);
        res.resize(std::max(n, 0));
        return res;
    };
    const std::string system = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
    const size_t n_system = tokenize(system).size();
    std::vector<llama_token> tokens = tokenize(system + "<|im_start|>user\n" + (text.empty() ? " " : text) + "<|im_end|>\n<|im_start|>assistant\n");
    if (n_system == 0 || tokens.size() <= n_system) {
        LOG_ERR("%s: failed to tokenize the prompt\n", __func__);
        return false;
    }
    if (tokens.size() > llama_n_ctx_seq(lctx)) {
        LOG_ERR("%s: the prompt has %zu tokens, the context holds %u\n", __func__, tokens.size(), llama_n_ctx_seq(lctx));
        return false;
    }

    const int n_embd  = llama_model_n_embd(model);
    const int n_batch = (int) llama_n_batch(lctx);
    rows.resize((tokens.size() - n_system) * n_embd);

    llama_memory_t mem = llama_get_memory(lctx);
    llama_memory_seq_rm(mem, 0, -1, -1);
    llama_set_embeddings_nextn(lctx, true, false);
    bool ok = true;
    for (size_t i = 0; ok && i < tokens.size(); i += n_batch) {
        const int n = (int) std::min(tokens.size() - i, (size_t) n_batch);
        ok = llama_decode(lctx, llama_batch_get_one(tokens.data() + i, n)) == 0;
        for (int j = 0; ok && j < n; j++) {
            if (i + j < n_system) {
                continue;
            }
            const float * row = llama_get_embeddings_nextn_ith(lctx, j);
            ok = row != nullptr;
            if (ok) {
                std::copy(row, row + n_embd, rows.begin() + (i + j - n_system) * n_embd);
            }
        }
    }
    llama_set_embeddings_nextn(lctx, false, false);
    llama_memory_seq_rm(mem, 0, -1, -1);
    if (!ok) {
        LOG_ERR("%s: the text model did not hand out its hidden states\n", __func__);
    }
    return ok;
}

int32_t mtmd_helper_gen_image(mtmd_context * ctx, llama_context * lctx, const char * prompt, const char * negative_prompt,
                              const mtmd_gen_image_params * params, unsigned char * rgba) {
    const int n_embd = llama_model_n_embd(llama_get_model(lctx));
    std::vector<float> text, text_neg;
    if (!gen_image_encode_prompt(lctx, prompt, text) ||
        (params->cfg_scale != 1.0f && !gen_image_encode_prompt(lctx, negative_prompt ? negative_prompt : "", text_neg))) {
        return 2;
    }
    return mtmd_gen_image(ctx, params, text.data(), text.size() / n_embd, text_neg.data(), text_neg.size() / n_embd, rgba);
}
