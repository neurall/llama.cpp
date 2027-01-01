// fork: the tokenizer of a file that holds weights and Hugging Face's tokenizer.json (Gemma 4 as LTX 2.5 publishes it), set as the keys our converter writes (conversion/gemma.py)
#include "llama-gguf-compat-fork.h"
#include "unicode.h"

#include <nlohmann/json.hpp>

#include <cstring>
#include <stdexcept>
#include <unordered_map>

void gguf_compat_tokenizer_json(gguf_context * g, const std::string & json, size_t n_vocab) {
    const auto j = nlohmann::json::parse(json, nullptr, false);
    if (!j.is_object() || !j.contains("model") || !j["model"].contains("vocab") || !j["model"].contains("merges")) {
        throw std::runtime_error("the tokenizer.json in this file cannot be read");
    }
    std::vector<std::string> tokens(n_vocab), merges;
    std::vector<int32_t> types(n_vocab, 5); // unused
    auto put = [&](size_t id, const std::string & text, int32_t type) {
        if (id >= n_vocab) {
            throw std::runtime_error("the tokenizer.json in this file has more tokens than the model");
        }
        tokens[id] = text;
        types[id]  = type;
    };
    for (const auto & [text, id] : j["model"]["vocab"].items()) {
        const bool byte = text.size() == 6 && text.compare(0, 3, "<0x") == 0 && text[5] == '>';
        put(id.get<size_t>(), text, byte ? 6 : 1);
    }
    for (const auto & t : j.value("added_tokens", nlohmann::json::array())) {
        const std::string text = t.at("content");
        bool visible = false; // the chat parser reads them
        for (const char * v : { "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|\"|>" }) { visible = visible || text == v; }
        put(t.at("id").get<size_t>(), text, visible || !t.value("special", false) ? 4 : 3); // user defined, control
    }
    for (size_t i = 0; i < n_vocab; i++) {
        if (tokens[i].empty()) { tokens[i] = "[PAD" + std::to_string(i) + "]"; }
    }
    for (const auto & m : j["model"]["merges"]) {
        if (m.is_string()) {
            merges.push_back(m);
            continue;
        }
        std::string both; // a space in a part is written as another sign, as in our converter: a space parts the two
        for (const auto & part : m) {
            both += both.empty() ? "" : " ";
            for (char c : part.get<std::string>()) { both += c == ' ' ? std::string("\xC4\xA0") : std::string(1, c); }
        }
        merges.push_back(both);
    }
    auto set_list = [&](const char * key, const std::vector<std::string> & v) {
        std::vector<const char *> p;
        for (const auto & s : v) { p.push_back(s.c_str()); }
        gguf_set_arr_str(g, key, p.data(), p.size());
    };
    set_list("tokenizer.ggml.tokens", tokens);
    set_list("tokenizer.ggml.merges", merges);
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
}

// Mistral's tekken words: a length of two bytes and the word, the most wanted first, each byte as a number of four; the special ones are keys and stand before them
void gguf_compat_tekken(gguf_context * g, const std::string & data, size_t n_vocab) {
    std::string bytes(data.size() / sizeof(float), 0);
    for (size_t i = 0; i < bytes.size(); i++) {
        float v;
        std::memcpy(&v, data.data() + i * sizeof(v), sizeof(v));
        bytes[i] = (char) (uint8_t) v;
    }
    auto shown = [](const std::string & word) { // as the tokens of GPT-2 are written
        std::string res;
        for (char c : word) { res += unicode_byte_to_utf8((uint8_t) c); }
        return res;
    };
    std::vector<std::string> tokens, merges;
    const int64_t special = gguf_find_key(g, "tokenizer.tekken.specials");
    for (size_t i = 0; special >= 0 && i < gguf_get_arr_n(g, special) && i < n_vocab; i++) { tokens.push_back(gguf_get_arr_str(g, special, i)); }
    std::vector<int32_t> types(tokens.size(), 3); // control

    std::unordered_map<std::string, size_t> rank;
    for (size_t at = 0; at + 2 <= bytes.size() && tokens.size() < n_vocab;) { // the file has more words than the model
        const size_t n = (uint8_t) bytes[at] | (size_t) (uint8_t) bytes[at + 1] << 8;
        if (n == 0 || at + 2 + n > bytes.size()) { break; }
        const std::string word = bytes.substr(at + 2, n);
        at += 2 + n;
        // the two words it is made of: the more wanted ones are joined first
        std::vector<std::string> parts;
        for (char c : word) { parts.emplace_back(1, c); }
        while (parts.size() > 2) {
            size_t best = SIZE_MAX, where = 0;
            for (size_t i = 0; i + 1 < parts.size(); i++) {
                const auto it = rank.find(parts[i] + parts[i + 1]);
                if (it != rank.end() && it->second < best) { best = it->second; where = i; }
            }
            if (best == SIZE_MAX) { break; }
            parts[where] += parts[where + 1];
            parts.erase(parts.begin() + where + 1);
        }
        if (parts.size() == 2) { merges.push_back(shown(parts[0]) + " " + shown(parts[1])); }
        rank.emplace(word, rank.size());
        tokens.push_back(shown(word));
        types.push_back(1);
    }
    if (tokens.size() != n_vocab) {
        throw std::runtime_error("the words in this file are fewer than the model has");
    }
    auto set_list = [&](const char * key, const std::vector<std::string> & v) {
        std::vector<const char *> p;
        for (const auto & s : v) { p.push_back(s.c_str()); }
        gguf_set_arr_str(g, key, p.data(), p.size());
    };
    gguf_set_val_str (g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str (g, "tokenizer.ggml.pre", "tekken");
    set_list("tokenizer.ggml.tokens", tokens);
    set_list("tokenizer.ggml.merges", merges);
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32 (g, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32 (g, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
}
