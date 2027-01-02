#pragma once

#include "common.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <functional>
#include <regex>
#include <string>
#include <utility>
#include <vector>

const std::string & common_chat_separator_fork(); // -ssep, in common/arg.cpp

inline std::string chat_short_option(const std::string & word) {
    return word == "-img" || word == "--img" ? "--image" : word == "-ref" || word == "-refs" || word == "--refs" ? "--ref" : word;
}

// -img fox: fox.png or fox.jpg, whichever is there. A name that is there as it stands, or not at all, stays as it is
inline std::string media_on_disk(const std::string & file) {
    std::error_code ec;
    if (!std::filesystem::exists(std::filesystem::u8path(file), ec)) {
        for (const char * end : { ".png", ".jpg", ".jpeg", ".webp" }) { if (std::filesystem::exists(std::filesystem::u8path(file + end), ec)) { return file + end; } }
    }
    return file;
}

// one model of a chain and what it is given in brackets, chat_chain_of()
struct chat_step {
    std::string name, text;
    std::vector<std::pair<std::string, std::string>> values;
    std::string message() const { // as it is written in a chat
        std::string res;
        for (auto [key, value] : values) {
            if (key == "img" || key == "image" || key == "ref" || key == "refs") { std::replace(value.begin(), value.end(), ';', ','); } // img=a;b, refs=c;d: a comma would end it in the brackets
            res += " --" + key + " " + (value.find_first_of(" \t'") == std::string::npos ? value : "\"" + value + "\"");
        }
        return !res.empty() ? std::string(common_chat_separator_fork()) + "-m " + name + res + common_chat_separator_fork() + " " + text : text.empty() ? name + "." : name + ". " + text;
    }
};
// What stands in the brackets at i, by commas: the model that does it when the first is the name of one, w=512 is a switch of it, all else is its text. Quotes are for a text with brackets, or one that is
// the name of a model. Returns where they end, behind them, npos: they do not close in this line
inline size_t chat_step_brackets(const std::string & text, size_t i, chat_step & step, const std::function<int(const std::string &)> & named = nullptr) {
    static const std::regex value(R"(^([a-z][a-z0-9-]*)\s*=\s*("[^"]*"|'[^']*'|[^\s"']+)$)"), word("^[A-Za-z0-9]+$");
    std::vector<std::string> parts(1);
    size_t end = i + 1;
    bool closed = false;
    for (char quote = 0, before = '('; end < text.size() && text[end] != '\n' && !closed; end++) {
        const char c = text[end];
        if (!quote && c == ')') { closed = true; continue; }
        if (!quote && (c == '"' || c == '\'') && (before == '(' || before == ',' || before == '=')) { quote = c; } // "don't" begins none
        else if (quote && c == quote) { const size_t next = text.find_first_not_of(" \t", end + 1); if (next != std::string::npos && (text[next] == ')' || text[next] == ',')) { quote = 0; } }
        if (c != ' ' && c != '\t') { before = c; }
        if (!quote && c == ',') { parts.emplace_back(); } else { parts.back() += c; }
    }
    if (!closed) { return std::string::npos; }
    const auto bare = [](const std::string & s) { return s.size() > 1 && (s[0] == '"' || s[0] == '\'') && s.back() == s[0] ? string_strip(s.substr(1, s.size() - 2)) : s; };
    for (size_t k = 0; k < parts.size(); k++) {
        const std::string part = string_strip(parts[k]);
        std::smatch m;
        if (k == 0 && named && std::regex_match(part, word)) {
            std::string name = part;
            for (char & c : name) { c = (char) std::tolower((unsigned char) c); }
            if (named(name + ".") == 1) { step.name = name; continue; }
        }
        if (std::regex_match(part, m, value)) { step.values.push_back({ m[1] == "w" ? "width" : m[1] == "h" ? "height" : m[1].str(), bare(m[2]) }); continue; }
        if (!part.empty()) { step.text += (step.text.empty() ? "" : ", ") + bare(part); }
    }
    return end;
}
