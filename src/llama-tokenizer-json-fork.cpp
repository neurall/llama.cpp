// fork: the tokenizer of a file that holds weights and Hugging Face's tokenizer.json (Gemma 4 as LTX 2.5 publishes it), set as the keys our converter writes (conversion/gemma.py)
#include "llama-gguf-compat-fork.h"

#include <nlohmann/json.hpp>

#include <stdexcept>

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
