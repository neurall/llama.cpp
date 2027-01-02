#pragma once

#include "common.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

const std::string & common_chat_separator_fork(); // -ssep, in common/arg.cpp

// the switches of a model that makes pictures, clips or sounds, and the field of a request that each means
inline const std::map<std::string, std::string> & picture_flag_fields() {
    static const std::map<std::string, std::string> fields = {
        { "-W", "width" }, { "--width", "width" }, { "-H", "height" }, { "--height", "height" }, { "--steps", "steps" }, { "-g", "cfg_scale" }, { "--cfg-scale", "cfg_scale" },
        { "-S", "flow_shift" }, { "--flow-shift", "flow_shift" }, { "--sampling-method", "sampling_method" }, { "--scheduler", "scheduler" },
        { "--negative-prompt", "negative_prompt" }, { "--video-frames", "video_frames" }, { "--fps", "fps" }, { "--seconds", "seconds" }, { "--scale", "scale" }, { "--strength", "strength" }, { "--up", "up" },
    };
    return fields;
}

// the short forms: -img, -w, -h, -cfg, and one dash for two in all of the table
inline std::string chat_short_option(const std::string & word) {
    static const std::map<std::string, std::string> shorts = { { "-img", "--image" }, { "--img", "--image" }, { "-fromto", "--image" }, { "--fromto", "--image" }, { "-w", "--width" }, { "-h", "--height" },
        { "-cfg", "--cfg-scale" }, { "-edit", "--edit" }, { "--cfg", "--cfg-scale" }, { "--w", "--width" }, { "--h", "--height" } }; // -seed stays: --seed is for the whole program
    const auto it = shorts.find(word);
    return it != shorts.end() ? it->second : word.size() > 2 && word[0] == '-' && word[1] != '-' && picture_flag_fields().count("-" + word) ? "-" + word : word;
}

// the name that was meant: "" = none is near enough
inline std::string chat_near(const std::string & word, const std::vector<std::string> & names) {
    std::string res;
    size_t best = word.size() < 4 ? 0 : word.size() < 7 ? 1 : 2; // letters that differ
    for (const auto & name : names) {
        std::vector<size_t> row(name.size() + 1), above, two;
        for (size_t k = 0; k <= name.size(); k++) { row[k] = k; }
        for (size_t i = 1; i <= word.size(); i++) {
            two = above; above = row;
            row[0] = i;
            for (size_t k = 1; k <= name.size(); k++) {
                row[k] = std::min({ above[k] + 1, row[k - 1] + 1, above[k - 1] + (word[i - 1] != name[k - 1]) });
                if (i > 1 && k > 1 && word[i - 1] == name[k - 2] && word[i - 2] == name[k - 1]) { row[k] = std::min(row[k], two[k - 2] + 1); } // two that changed places
            }
        }
        if (row.back() > 0 && row.back() <= best) { best = row.back() - 1; res = name; }
    }
    return res;
}
// 300x500 or 300,500: both sizes in one
inline bool picture_sizes(const std::string & value, std::string & w, std::string & h) {
    static const std::regex two("^([0-9]+)[x,]([0-9]+)$");
    std::smatch m;
    if (!std::regex_match(value, m, two)) { return false; }
    w = m[1]; h = m[2];
    return true;
}
// -wh 300x500 is -w 300 -h 500, -gwh the same for all models of a line
inline std::vector<std::string> picture_sizes_apart(const std::vector<std::string> & args) {
    std::vector<std::string> res;
    for (size_t i = 0; i < args.size(); i++) {
        std::string w, h;
        if ((args[i] == "-wh" || args[i] == "-gwh") && i + 1 < args.size() && picture_sizes(args[i + 1], w, h)) {
            const std::string g = args[i] == "-gwh" ? "-g" : "-";
            res.insert(res.end(), { g + "w", w, g + "h", h });
            i++;
            continue;
        }
        res.push_back(args[i]);
    }
    return res;
}

// is this a switch of such a model in a line of a terminal? -h is the height before a number, else the help
inline bool picture_flag_at(const std::vector<std::string> & args, size_t i) {
    return i + 1 < args.size() && (picture_flag_fields().count(chat_short_option(args[i])) || args[i] == "-seed" || chat_short_option(args[i]) == "--edit") && (args[i] != "-h" || (!args[i + 1].empty() && std::isdigit((unsigned char) args[i + 1][0])));
}

// -widht 512: a switch that is none of them, but near to one. "": there is none
inline std::string picture_flag_wrong(const std::vector<std::string> & args) {
    std::vector<std::string> names;
    for (const auto & [flag, field] : picture_flag_fields()) { if (flag.rfind("--", 0) == 0) { names.push_back(flag.substr(2)); } }
    for (size_t i = 1; i + 1 < args.size(); i++) {
        if (args[i].size() < 3 || args[i][0] != '-' || picture_flag_at(args, i)) { continue; }
        const std::string meant = chat_near(args[i].substr(args[i].find_first_not_of('-') == std::string::npos ? 0 : args[i].find_first_not_of('-')), names);
        if (!meant.empty()) { return args[i] + " is no switch here, is it -" + meant + "?"; }
    }
    return "";
}

// -gw 512, -gsteps 8: the switch for all models of the line. "": it is none. -gseed is the --seed of the whole program
inline std::string picture_flag_of_all(const std::vector<std::string> & args, size_t i) {
    if (i + 1 >= args.size() || args[i].size() < 3 || args[i].compare(0, 2, "-g") != 0) { return ""; }
    const std::string one = "-" + args[i].substr(2);
    return picture_flag_at({ one, args[i + 1] }, 0) ? one : "";
}

// "..." and '...' hold spaces; a backslash is a backslash, for the paths of Windows
inline std::vector<std::string> chat_words(const std::string & line) {
    std::vector<std::string> res;
    std::string word;
    char quote = 0;
    bool open = false;
    for (const char c : line) {
        if (quote ? c == quote : c == '"' || c == '\'') {
            quote = quote ? 0 : c;
            open  = true;
        } else if (!quote && (c == ' ' || c == '\t' || c == '\n' || c == '\r')) {
            if (open) { res.push_back(word); }
            word.clear();
            open = false;
        } else {
            word += c;
            open = true;
        }
    }
    if (quote) { throw std::invalid_argument("a quote is not closed"); }
    if (open)  { res.push_back(word); }
    res = picture_sizes_apart(res);
    for (auto & w : res) { w = chat_short_option(w); }
    return res;
}

// the words of a prompt that stand in a file's name, so that a game made from the files says what each one is: "A red fox, sitting." and "512x512" are red-fox-sitting-512x512
inline std::string media_words(const std::string & prompt, const std::string & size = "") {
    static constexpr size_t most = 40;
    std::string res, word;
    for (const char c : prompt + " ") {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) { word += c; continue; }
        if (c >= 'A' && c <= 'Z') { word += (char) (c - 'A' + 'a'); continue; }
        if (res.size() + word.size() + 1 > most) { break; }
        if (!word.empty() && word != "a" && word != "an" && word != "the") { res += (res.empty() ? "" : "-") + word; }
        word.clear();
    }
    return res + (res.empty() || size.empty() ? "" : "-") + size;
}

// how well a word names a file without its ending, fl2_2_red-fox: 3 it is the name, 2 parts of it (fl2_2, red-fox), 1 words of it (fox), 0 not at all. A prompt counts as its words
inline int media_named(const std::string & stem, const std::string & said) {
    std::string word = said.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") == std::string::npos ? said : media_words(said);
    if (stem == said || stem == word) { return 3; }
    if (word.empty()) { return 0; }
    const auto has = [](const std::string & all, const std::string & part, char end) { return (end + all + end).find(end + part + end) != std::string::npos; };
    if (has(stem, word, '_')) { return 2; }
    std::string all = stem;
    std::replace(all.begin(), all.end(), '_', '-');
    std::replace(word.begin(), word.end(), '_', '-');
    return has(all, word, '-');
}

// which kind of file a model reads: reads = "glb", "mp4 glb", what it likes best first. 0 is the first kind, -1 none of them. Nothing said: every kind, pictures first
inline int media_kind_rank(const std::string & end, const std::string & reads) {
    static const std::vector<std::vector<std::string>> kinds = { { ".png", ".jpg", ".jpeg", ".webp" }, { ".mp4", ".webm", ".mov" }, { ".glb" }, { ".wav", ".mp3" } };
    std::istringstream each(reads.empty() ? "png mp4 glb wav" : reads);
    int rank = 0;
    for (std::string kind; each >> kind; rank++) {
        for (const auto & k : kinds) { if (k[0] == "." + kind && std::find(k.begin(), k.end(), end) != k.end()) { return rank; } }
    }
    return -1;
}

// -img fox: fox.png or fox.jpg, whichever is there, else the file of the folder that the word names best, of the kinds that the model reads, and then the newest. A name that is there as it stands, or
// nowhere, stays as it is
inline std::string media_on_disk(const std::string & file, const std::string & reads = "", bool as_named = false) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path path = fs::u8path(file);
    if (file.empty() || fs::is_regular_file(path, ec)) { return file; }
    const std::string asked = path.extension().u8string();
    const bool has_end = media_kind_rank(asked, "") >= 0;
    const std::string word = has_end ? path.stem().u8string() : path.filename().u8string();
    std::string res = file;
    std::tuple<int, int, fs::file_time_type> best = { as_named ? 2 : 0, -99, {} };
    for (fs::directory_iterator it(path.has_parent_path() ? path.parent_path() : fs::path("."), ec), last; !ec && it != last; it.increment(ec)) {
        const std::string end = it->path().extension().u8string();
        const int rank = media_kind_rank(end, has_end ? "" : reads);
        if (rank < 0 || (has_end && end != asked)) { continue; }
        std::error_code none;
        const int fits = media_named(it->path().stem().u8string(), word);
        const std::tuple<int, int, fs::file_time_type> of = { fits, -rank, it->last_write_time(none) };
        if (fits > (as_named ? 2 : 0) && of > best) { best = of; res = (path.has_parent_path() ? it->path() : it->path().filename()).u8string(); }
    }
    return res;
}

// one model of a chain and what it is given in brackets, chat_chain_of()
struct chat_step {
    std::string name, text;
    std::vector<std::pair<std::string, std::string>> values;
    std::string message() const { // as it is written in a chat
        std::string res;
        for (auto [key, value] : values) {
            if (key == "img" || key == "image" || key == "fromto") { std::replace(value.begin(), value.end(), ';', ','); } // img=a;b, fromto=c;d: a comma would end it in the brackets
            res += " --" + key + " " + (value.find_first_of(" \t'") == std::string::npos ? value : "\"" + value + "\"");
        }
        return !res.empty() ? std::string(common_chat_separator_fork()) + "-m " + name + res + common_chat_separator_fork() + " " + text : text.empty() ? name + "." : name + ". " + text;
    }
};
// up=2x, up=up2, up=up2,4x: what the step makes is made larger by a step of its own behind it. false: it is neither a size nor a word
inline bool chat_up_of(const std::string & value, chat_step & step) {
    static const std::regex size("^x?([1-9])x?$"), word("^[A-Za-z][A-Za-z0-9_-]*$");
    step = {};
    step.name = "upscale";
    std::istringstream all(value);
    bool any = false;
    for (std::string part; std::getline(all, part, ',');) {
        part = string_strip(part);
        std::smatch m;
        if (std::regex_match(part, m, size)) { step.values = { { "scale", m[1] } }; } else if (std::regex_match(part, word)) { step.name = part; } else { return false; }
        any = true;
    }
    return any;
}
// type: what a model is for. gup, given for the whole line, is for those that make pictures and clips and have no such step behind them
inline std::vector<chat_step> chat_with_larger(const std::vector<chat_step> & chain, const std::function<std::string(const std::string &)> & type) {
    std::vector<chat_step> res;
    const auto is = [&](size_t i, const char * what) { return i < chain.size() && type(chain[i].name).rfind(what, 0) == 0; };
    for (size_t i = 0; i < chain.size(); i++) {
        chat_step step = chain[i], larger;
        bool add = false;
        for (size_t k = step.values.size(); k-- > 0;) {
            const auto [key, value] = step.values[k];
            if (key != "up" && key != "gup") { continue; }
            if (key == "up" || ((is(i, "Pictures and clips") || is(i, "Clips")) && !is(i + 1, "Larger"))) { add = chat_up_of(value, larger); }
            step.values.erase(step.values.begin() + k);
        }
        res.push_back(step);
        if (add) { res.push_back(larger); }
    }
    return res;
}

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
        if (std::string w, h; std::regex_match(part, m, value) && m[1] == "wh" && picture_sizes(bare(m[2]), w, h)) { step.values.push_back({ "width", w }); step.values.push_back({ "height", h }); continue; }
        if (std::regex_match(part, m, value)) { step.values.push_back({ m[1] == "w" ? "width" : m[1] == "h" ? "height" : m[1] == "cfg" ? "cfg-scale" : m[1].str(), bare(m[2]) }); continue; }
        if (!part.empty()) { step.text += (step.text.empty() ? "" : ", ") + bare(part); }
    }
    return end;
}
