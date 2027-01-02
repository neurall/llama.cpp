#pragma once

#include "common.h"

#include <cstring>
#include <regex>
#include <string>
#include <utility>
#include <vector>

const std::string & common_chat_separator_fork(); // -ssep, in common/arg.cpp

// one model of a chain and what it is given in brackets, chat_chain_of()
struct chat_step {
    std::string name, text;
    std::vector<std::pair<std::string, std::string>> values;
    std::string message() const { // as it is written in a chat
        std::string res;
        for (const auto & [key, value] : values) { res += " --" + key + " " + (value.find_first_of(" \t'") == std::string::npos ? value : "\"" + value + "\""); }
        return !res.empty() ? std::string(common_chat_separator_fork()) + "-m " + name + res + common_chat_separator_fork() + " " + text : text.empty() ? name + "." : name + ". " + text;
    }
};
// what stands in the brackets at i, and where it ends, behind them. npos: they do not close in this line
inline size_t chat_step_brackets(const std::string & text, size_t i, chat_step & step) {
    static const std::regex value(R"(^\s*([a-z][a-z0-9-]*)\s*=\s*("[^"]*"|'[^']*'|[^\s,"')]+)\s*(,|$))");
    const auto bare = [](std::string s) { s = string_strip(s); return s.size() > 1 && (s[0] == '"' || s[0] == '\'') && s.back() == s[0] ? string_strip(s.substr(1, s.size() - 2)) : s; };
    size_t end = i + 1;
    std::string inside, last;
    bool closed = false;
    for (char quote = 0, before = '('; end < text.size() && text[end] != '\n' && !closed; end++) {
        const char c = text[end];
        if (!quote && c == ')') { closed = true; continue; }
        if (!quote && (c == '"' || c == '\'') && (before == '(' || before == ',' || before == '=')) { quote = c; } // "don't" begins none
        else if (quote && c == quote) { const size_t next = text.find_first_not_of(" \t", end + 1); if (next != std::string::npos && (text[next] == ')' || text[next] == ',')) { quote = 0; } }
        if (c != ' ' && c != '\t') { before = c; }
        inside += c;
    }
    if (!closed) { return std::string::npos; }
    const auto take = [&](const std::smatch & m) { if (m[1] == "h") { step.name = bare(m[2]); } else { step.values.push_back({ m[1], bare(m[2]) }); } };
    std::smatch m;
    while (std::regex_search(inside, m, value)) { take(m); inside = m.suffix(); }
    // behind the text too: 'walk', h=aam
    static const std::regex behind(R"(^(".*?"|'.*?')\s*,((?:\s*[a-z][a-z0-9-]*\s*=\s*(?:"[^"]*"|'[^']*'|[^\s,"')]+)\s*(?:,|$))+)$)");
    inside = string_strip(inside);
    if (std::regex_match(inside, m, behind)) {
        std::string words = m[1], rest = m[2];
        std::smatch v;
        while (std::regex_search(rest, v, value)) { take(v); rest = v.suffix(); }
        inside = words;
    }
    step.text = bare(inside);
    return end;
}
