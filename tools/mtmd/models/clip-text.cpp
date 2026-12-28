#include "../mtmd-gen-image.h"

#include <cstring>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <unordered_map>

// The text encoders of Stable Diffusion: CLIP, which lies in the same file. Ported from stable-diffusion.cpp

//
// tokenizer
//

static const char * const MERGES[] = {
#include "../mtmd-clip-merges.inc"
};

static std::string utf8(uint32_t c) { // below 0x800
    return c < 0x80 ? std::string(1, (char) c) : std::string{ (char) (0xC0 | (c >> 6)), (char) (0x80 | (c & 0x3F)) };
}

struct clip_vocab {
    std::string of_byte[256]; // the letter that stands for it
    std::unordered_map<std::string, int> ids, ranks; // of a piece, of two pieces with a space between them

    clip_vocab() {
        std::vector<int> order;
        for (const auto & [a, b] : { std::pair<int, int>(33, 126), { 161, 172 }, { 174, 255 } }) {
            for (int i = a; i <= b; i++) {
                order.push_back(i);
                of_byte[i] = utf8(i);
            }
        }
        for (int i = 0, n = 0; i < 256; i++) {
            if (of_byte[i].empty()) {
                order.push_back(i);
                of_byte[i] = utf8(256 + n++);
            }
        }
        int id = 0;
        for (const char * end : { "", "</w>" }) {
            for (int b : order) {
                ids[of_byte[b] + end] = id++;
            }
        }
        for (const char * text : MERGES) {
            for (const char * p = text; *p;) {
                const char * end = std::strchr(p, '\n');
                std::string pair(p, end);
                ranks.emplace(pair, (int) ranks.size());
                pair.erase(pair.find(' '), 1);
                ids[pair] = id++;
                p = end + 1;
            }
        }
    }
};

std::vector<int32_t> mtmd_gen_image_clip_tokens(const std::string & text) {
    static const clip_vocab vocab;
    // words, single digits and runs of other signs. shortcut: every sign beyond ASCII counts as a letter; use the tables of the text models when such prompts matter
    enum { SPACE, LETTER, DIGIT, OTHER };
    auto kind = [](char c) {
        const unsigned char u = c;
        return u >= 128 || std::isalpha(u) ? LETTER : std::isdigit(u) ? DIGIT : std::isspace(u) ? SPACE : OTHER;
    };
    std::string s = text;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return c < 128 ? (char) std::tolower(c) : (char) c; });
    std::vector<int32_t> res;
    for (size_t i = 0; i < s.size();) {
        const int k = kind(s[i]);
        size_t n = 1;
        if (k == SPACE) {
            i++;
            continue;
        }
        bool ending = false;
        for (const char * e : { "'s", "'t", "'re", "'ve", "'m", "'ll", "'d" }) {
            if (!ending && s.compare(i, std::strlen(e), e) == 0) {
                n = std::strlen(e);
                ending = true;
            }
        }
        while (!ending && k != DIGIT && i + n < s.size() && kind(s[i + n]) == k) {
            n++;
        }
        std::vector<std::string> pieces;
        for (size_t j = i; j < i + n; j++) {
            // a letter of several bytes is several pieces too
            pieces.push_back(vocab.of_byte[(unsigned char) s[j]]);
        }
        pieces.back() += "</w>";
        while (pieces.size() > 1) {
            int best = INT32_MAX;
            std::string left, right;
            for (size_t j = 0; j + 1 < pieces.size(); j++) {
                const auto it = vocab.ranks.find(pieces[j] + " " + pieces[j + 1]);
                if (it != vocab.ranks.end() && it->second < best) {
                    best  = it->second;
                    left  = pieces[j];
                    right = pieces[j + 1];
                }
            }
            if (best == INT32_MAX) {
                break;
            }
            std::vector<std::string> next;
            for (size_t j = 0; j < pieces.size(); j++) {
                if (j + 1 < pieces.size() && pieces[j] == left && pieces[j + 1] == right) {
                    next.push_back(left + right);
                    j++;
                } else {
                    next.push_back(pieces[j]);
                }
            }
            pieces.swap(next);
        }
        for (const auto & p : pieces) {
            res.push_back(vocab.ids.at(p));
        }
        i += n;
    }
    return res;
}

std::vector<int32_t> mtmd_gen_image_clip_chunks(const std::vector<int32_t> & tokens, bool pad_with_end) {
    static constexpr int n_words = mtmd_graph_clip::n_places - 2, BEGIN = 49406, END = 49407;
    std::vector<int32_t> res;
    for (size_t i = 0; i == 0 || i < tokens.size(); i += n_words) {
        const size_t n = std::min<size_t>(n_words, tokens.size() - i);
        res.push_back(BEGIN);
        res.insert(res.end(), tokens.begin() + i, tokens.begin() + i + n);
        res.push_back(END);
        res.resize((i / n_words + 1) * mtmd_graph_clip::n_places, pad_with_end ? END : 0);
    }
    return res;
}

//
// graph
//

ggml_tensor * mtmd_graph_clip::norm(ggml_tensor * x, const std::string & name) const {
    return ggml_add(ctx0, ggml_mul(ctx0, ggml_norm(ctx0, x, 1e-5f), weight(name + ".weight")), weight(name + ".bias"));
}

ggml_tensor * mtmd_graph_clip::linear(ggml_tensor * x, const std::string & name) const {
    return ggml_add(ctx0, ggml_mul_mat(ctx0, weight(name + ".weight"), x), weight(name + ".bias"));
}

ggml_cgraph * mtmd_graph_clip::build(int n_chunks) {
    GGML_ASSERT(lanes.empty());
    const bool xl = has("text.1.embeddings.token_embedding.weight");
    ggml_tensor * mask  = input(GGML_TYPE_F16, "inp_mask", n_places, n_places);
    ggml_tensor * place = input(GGML_TYPE_I32, "inp_place", n_places);
    ggml_tensor * rows = nullptr, * meaning = nullptr;
    for (int e = 0; e <= (int) xl; e++) {
        const std::string net = "text." + std::to_string(e);
        ggml_tensor * tokens = input(GGML_TYPE_I32, ("inp_tokens_" + std::to_string(e)).c_str(), (int64_t) n_places * n_chunks);
        ggml_tensor * x = ggml_get_rows(ctx0, weight(net + ".embeddings.token_embedding.weight"), tokens);
        const int64_t n_embd = x->ne[0];
        const int n_head = n_embd == 768 ? 12 : (int) n_embd / 64;
        x = ggml_reshape_3d(ctx0, x, n_embd, n_places, n_chunks);
        x = ggml_add(ctx0, x, ggml_get_rows(ctx0, weight(net + ".embeddings.position_embedding.weight"), place));
        int n_layer = 0;
        while (has(net + ".encoder.layers." + std::to_string(n_layer) + ".layer_norm1.weight")) {
            n_layer++;
        }
        // the first Stable Diffusion reads the last layer, the later ones the one before it. Some files of 2.1 come without the last one
        const int n_read = n_embd == 1024 ? 23 : n_embd == 1280 ? 31 : xl ? 11 : 12;
        if (n_layer < n_read) {
            throw std::runtime_error("the text encoder has only " + std::to_string(n_layer) + " layers");
        }
        ggml_tensor * read = nullptr;
        for (int il = 0; il < (e == 1 ? n_layer : n_read); il++) {
            const std::string name = net + ".encoder.layers." + std::to_string(il);
            ggml_tensor * y = norm(x, name + ".layer_norm1");
            auto heads = [&](const char * proj) {
                return ggml_permute(ctx0, ggml_reshape_4d(ctx0, linear(y, name + ".self_attn." + proj), n_embd / n_head, n_head, n_places, n_chunks), 0, 2, 1, 3);
            };
            ggml_tensor * q = heads("q_proj"), * k = ggml_cast(ctx0, heads("k_proj"), GGML_TYPE_F16), * v = ggml_cast(ctx0, heads("v_proj"), GGML_TYPE_F16);
            y = ggml_flash_attn_ext(ctx0, q, k, v, mask, 1.0f / std::sqrt((float) n_embd / n_head), 0.0f, 0.0f);
            ggml_prec_set_acc(y, GGML_PREC_F32);
            x = ggml_add(ctx0, x, linear(ggml_reshape_3d(ctx0, y, n_embd, n_places, n_chunks), name + ".self_attn.out_proj"));
            y = linear(norm(x, name + ".layer_norm2"), name + ".mlp.fc1");
            y = n_embd == 768 ? ggml_gelu_quick(ctx0, y) : ggml_gelu_erf(ctx0, y); // the first encoder learned with the quick one
            x = ggml_add(ctx0, x, linear(y, name + ".mlp.fc2"));
            if (il == n_read - 1) {
                read = xl ? x : norm(x, net + ".final_layer_norm");
            }
        }
        rows = rows ? ggml_concat(ctx0, rows, read, 0) : read;
        if (e == 1) { // the row of the end of the prompt says what all of it means
            ggml_tensor * end = input(GGML_TYPE_I32, "inp_end", 1);
            x = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, norm(x, net + ".final_layer_norm"), n_embd, (int64_t) n_places * n_chunks), end);
            meaning = ggml_mul_mat(ctx0, weight(net + ".text_projection"), x);
        }
    }
    rows = ggml_reshape_2d(ctx0, rows, rows->ne[0], (int64_t) n_places * n_chunks);
    if (xl) {
        ggml_tensor * sizes = ggml_timestep_embedding(ctx0, input(GGML_TYPE_F32, "inp_sizes", 6), 256, 10000);
        ggml_tensor * vector = ggml_concat(ctx0, ggml_reshape_1d(ctx0, meaning, meaning->ne[0]), ggml_reshape_1d(ctx0, sizes, ggml_nelements(sizes)), 0);
        const int64_t w = rows->ne[0], n = (vector->ne[0] + w - 1) / w;
        rows = ggml_concat(ctx0, rows, ggml_reshape_2d(ctx0, ggml_pad(ctx0, vector, (int) (n * w - vector->ne[0]), 0, 0, 0), w, n), 1);
    }
    return finish(rows);
}
