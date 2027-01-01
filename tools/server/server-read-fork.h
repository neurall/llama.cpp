#pragma once
// fork: ".read [-r] PATH [PATTERN ...]" in a chat: text files for a text model. The question stands behind the command's dot or on the next lines; without one the server tells what it read,
// and the files count for every later message of the chat. They are read again for each request, so the page and the history hold only the command
#include "server-commands-fork.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

struct read_asked {
    bool deep = false;                 // -r: folders below too
    std::string path;                  // may have * and ? in any part
    std::vector<std::string> patterns; // for the names in the folder, one has to fit
};

// "*a*.txt|lst": *a*.txt and *a*.lst
inline std::vector<std::string> read_patterns(const std::string & word) {
    std::vector<std::string> res;
    for (const auto & one : string_split<std::string>(word, '|')) {
        if (one.empty()) { continue; }
        const bool ending = !res.empty() && one.find_first_of("*?.") == std::string::npos;
        const size_t dot = ending ? res[0].rfind('.') : std::string::npos;
        res.push_back(dot == std::string::npos ? one : res[0].substr(0, dot + 1) + one);
    }
    return res;
}

// * any letters, ? one letter; large and small letters are the same
inline bool read_fits(const std::string & pattern, const std::string & name) {
    const auto low = [](char c) { return (char) std::tolower((unsigned char) c); };
    size_t p = 0, n = 0, star = std::string::npos, from = 0;
    while (n < name.size()) {
        if (p < pattern.size() && pattern[p] == '*') { star = p++; from = n; continue; }
        if (p < pattern.size() && pattern[p] == '?') { // one letter of UTF-8 may have several bytes
            for (n++; n < name.size() && ((unsigned char) name[n] & 0xC0) == 0x80;) { n++; }
            p++;
            continue;
        }
        if (p < pattern.size() && low(pattern[p]) == low(name[n])) { p++; n++; continue; }
        if (star == std::string::npos) { return false; }
        p = star + 1;
        n = ++from;
    }
    while (p < pattern.size() && pattern[p] == '*') { p++; }
    return p == pattern.size();
}

// The command on the first line of a text, or on the second behind the name of a model. before: the lines in front of it, rest: the question. false: none
inline bool read_command(const std::string & text, read_asked & asked, std::string & before, std::string & rest) {
    size_t start = text.find_first_not_of(" \t\r\n");
    for (int i = 0; i < 2 && start != std::string::npos; i++) {
        const size_t end = std::min(text.find('\n', start), text.size());
        std::string line = text.substr(start, end - start), word = line.substr(0, 6);
        for (char & c : word) { c = (char) std::tolower((unsigned char) c); }
        if (word.size() == 6 && word.compare(0, 5, ".read") == 0 && strchr(" \t", word[5])) {
            size_t stop = line.size();
            char quote = 0;
            for (size_t k = 6; k < line.size(); k++) { // a dot with a space behind it ends the command, one in a name does not
                const char c = line[k];
                if (quote) { quote = c == quote ? 0 : quote; continue; }
                if (c == '"' || (c == '\'' && strchr(" \t", line[k - 1]))) { quote = c; continue; }
                if (c == '.' && !strchr(" \t./\\", line[k - 1]) && (k + 1 == line.size() || strchr(" \t\r", line[k + 1]))) { stop = k; break; }
            }
            asked = {};
            for (const auto & w : chat_words(line.substr(6, stop - 6))) {
                if (w == "-r" || w == "-R") { asked.deep = true; } else if (asked.path.empty()) { asked.path = w; } else { for (auto & p : read_patterns(w)) { asked.patterns.push_back(p); } }
            }
            if (asked.path.empty()) { throw std::invalid_argument("read takes a file or a folder: .read /books/*.txt"); }
            before = text.substr(0, start);
            rest   = string_strip((stop < line.size() ? line.substr(stop + 1) : "") + text.substr(end));
            return true;
        }
        start = text.find_first_not_of(" \t\r\n", end);
    }
    return false;
}

// the files that are asked for, in the order of their names
inline std::vector<std::filesystem::path> read_found(const read_asked & asked) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path root = fs::u8path(asked.path);
    std::vector<std::string> parts, names = asked.patterns; // parts: of the path from the first one with a star on
    const auto starred = [](const std::string & s) { return s.find_first_of("*?|") != std::string::npos; };
    if (starred(asked.path)) {
        fs::path fixed;
        for (const auto & p : root) {
            const std::string one = p.u8string();
            if (parts.empty() && !starred(one)) { fixed /= p; } else { parts.push_back(one); }
        }
        root = fixed.empty() ? fs::path(".") : fixed;
        if (names.empty()) { names = read_patterns(parts.back()); parts.pop_back(); }
    } else if (!fs::is_directory(root, ec)) {
        return fs::is_regular_file(root, ec) ? std::vector<fs::path> { root } : std::vector<fs::path>();
    }
    std::vector<fs::path> folders = { root }, res;
    for (const auto & part : parts) {
        std::vector<fs::path> next;
        for (const auto & folder : folders) {
            if (!starred(part)) { if (fs::is_directory(folder / fs::u8path(part), ec)) { next.push_back(folder / fs::u8path(part)); } continue; }
            for (fs::directory_iterator it(folder, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end; it.increment(ec)) {
                if (it->is_directory(ec) && read_fits(part, it->path().filename().u8string())) { next.push_back(it->path()); }
            }
        }
        folders = std::move(next);
    }
    const auto take = [&](const fs::directory_entry & e) {
        std::error_code bad;
        const std::string name = e.path().filename().u8string();
        if (e.is_regular_file(bad) && (names.empty() || std::any_of(names.begin(), names.end(), [&](const std::string & p) { return read_fits(p, name); }))) { res.push_back(e.path()); }
    };
    for (const auto & folder : folders) {
        ec.clear();
        if (asked.deep) {
            for (fs::recursive_directory_iterator it(folder, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end; it.increment(ec)) { take(*it); }
        } else {
            for (fs::directory_iterator it(folder, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end; it.increment(ec)) { take(*it); }
        }
    }
    std::sort(res.begin(), res.end());
    return res;
}

// The text of a file as UTF-8. Windows writes UTF-16 too, and old files have one byte a letter. false: it is no text
inline bool read_text(std::string & data) {
    const auto put = [](std::string & to, uint32_t c) {
        if (c < 0x80) { to += (char) c; }
        else if (c < 0x800) { to += (char) (0xC0 | c >> 6); to += (char) (0x80 | (c & 63)); }
        else if (c < 0x10000) { to += (char) (0xE0 | c >> 12); to += (char) (0x80 | (c >> 6 & 63)); to += (char) (0x80 | (c & 63)); }
        else { to += (char) (0xF0 | c >> 18); to += (char) (0x80 | (c >> 12 & 63)); to += (char) (0x80 | (c >> 6 & 63)); to += (char) (0x80 | (c & 63)); }
    };
    const auto at = [&](size_t i) { return (uint32_t) (unsigned char) data[i]; };
    std::string res;
    if (data.size() >= 2 && ((at(0) == 0xFF && at(1) == 0xFE) || (at(0) == 0xFE && at(1) == 0xFF))) {
        const size_t high = at(0) == 0xFF ? 1 : 0;
        for (size_t i = 2; i + 1 < data.size(); i += 2) {
            uint32_t c = at(i + high) << 8 | at(i + 1 - high);
            if (c >= 0xD800 && c < 0xDC00 && i + 3 < data.size()) {
                i += 2;
                c = 0x10000 + ((c - 0xD800) << 10) + ((at(i + high) << 8 | at(i + 1 - high)) & 0x3FF);
            }
            put(res, c);
        }
        data = std::move(res);
        return true;
    }
    if (data.compare(0, 3, "\xEF\xBB\xBF") == 0) { data.erase(0, 3); }
    if (data.find('\0') != std::string::npos) { return false; }
    if (is_valid_utf8(data)) { return true; }
    for (size_t i = 0; i < data.size(); i++) { put(res, at(i)); } // shortcut: read as Latin-1, so a few letters of other code pages come out wrong; name the code page when someone needs it
    data = std::move(res);
    return true;
}

static constexpr size_t READ_MOST_B = 64u << 20; // shortcut: about 16 million tokens, more than any model reads; the model's own context when it is known here

// Puts the files of every .read into the messages of a request. Returns what the server answers when the last message only reads, "" when a model is to answer.
// allowed: may this file be read
inline std::string read_into(json & body, const std::function<bool(const std::string &)> & allowed) {
    if (!body.contains("messages") || !body["messages"].is_array()) { return ""; }
    json & messages = body["messages"];
    for (size_t i = 0; i < messages.size(); i++) {
        json & m = messages[i];
        if (json_value(m, "role", std::string()) != "user" || !m.contains("content")) { continue; }
        json * place = m["content"].is_string() ? &m["content"] : nullptr;
        if (m["content"].is_array()) { for (auto & part : m["content"]) { if (json_value(part, "type", std::string()) == "text" && part.contains("text") && part["text"].is_string()) { place = &part["text"]; break; } } }
        if (!place) { continue; }
        const bool last = i + 1 == messages.size();
        read_asked asked;
        std::string before, rest, texts, told;
        try {
            if (!read_command(place->get<std::string>(), asked, before, rest)) { continue; }
            const auto files = read_found(asked);
            if (files.empty()) { throw std::invalid_argument("no file fits " + asked.path + (asked.patterns.empty() ? "" : " " + string_join(asked.patterns, " ")) + (asked.deep ? "" : ". `.read -r` looks in the folders below too")); }
            size_t n = 0, skipped = 0;
            for (const auto & file : files) {
                const std::string name = file.u8string();
                if (!allowed(name)) { throw std::invalid_argument("this server may not read " + name); }
                std::error_code ec;
                const auto size = std::filesystem::file_size(file, ec);
                if (ec) { skipped++; continue; }
                if (texts.size() + size > READ_MOST_B) {
                    // a large file that is no text does not count
                    std::ifstream look(file, std::ios::binary);
                    std::string head(4096, '\0');
                    look.read(head.data(), (std::streamsize) head.size());
                    head.resize((size_t) look.gcount());
                    if (!read_text(head)) { skipped++; continue; }
                    throw std::invalid_argument("these files have more than " + std::to_string(READ_MOST_B >> 20) + " MB of text, more than a model can read. Name fewer");
                }
                std::ifstream in(file, std::ios::binary);
                std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                if (!read_text(data)) { skipped++; continue; }
                n++;
                if (n <= 50) { told += "| " + string_format("%.1f", data.size() / 1024.0) + " KiB | " + name + " |\n"; }
                texts += "File " + name + ":\n\n" + data + "\n\nEnd of file " + file.filename().u8string() + ".\n\n";
            }
            if (!n) { throw std::invalid_argument("none of the " + std::to_string(files.size()) + " files is a text"); }
            told = "Read " + std::to_string(n) + (n == 1 ? " file" : " files") + string_format(", %.1f KiB of text", texts.size() / 1024.0) + (skipped ? ", " + std::to_string(skipped) + " that are no text left out" : "") + ". Now ask about " + (n == 1 ? "it" : "them") + ".\n\n| size | file |\n|---:|---|\n" + told +
                (n > 50 ? "\nand " + std::to_string(n - 50) + " more\n" : "");
        } catch (const std::exception & e) {
            if (last) { throw; }
            texts = std::string("(The files that were read here are not there any more: ") + e.what() + ")\n\n";
        }
        *place = before + texts + rest;
        if (!rest.empty()) { continue; }
        if (last) { return told; }
        json & next = messages[i + 1]; // the server's own answer: a message with it would count as a command and be left out
        if (json_value(next, "role", std::string()) == "assistant") { next["content"] = "I have read it."; }
    }
    return "";
}
