#pragma once
// fork: settings.ini beside the program: what the chat page keeps for everyone who opens it. [global], [global Text], [model q36], [profile Text my prose], below each its keys and values.
// [folders] models = the folders that a chat named with .models, commas between them
// The page sends whole sections; one that is null goes away
// enabledl = 1 above all sections: files of every licence are downloaded. Written by hand, no page sees or changes it
#include "json.h"

#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

using settings_sections = std::map<std::string, std::map<std::string, std::string>>;

inline settings_sections settings_read(const std::string & text) {
    settings_sections res;
    std::map<std::string, std::string> top, * to = &top; // keys above all sections
    const auto trimmed = [](const std::string & s) { const size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r"); return a == std::string::npos ? std::string() : s.substr(a, b - a + 1); };
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        line = trimmed(line);
        if (line.empty() || line[0] == ';' || line[0] == '#') { continue; }
        if (line[0] == '[' && line.back() == ']') { to = &res[line.substr(1, line.size() - 2)]; continue; }
        const size_t is = line.find('=');
        if (to && is != std::string::npos) { (*to)[trimmed(line.substr(0, is))] = trimmed(line.substr(is + 1)); }
    }
    if (!top.empty()) { res[""] = top; }
    return res;
}

inline std::string settings_text(const settings_sections & all) {
    std::string res = "; The settings of the chat page. global: on = 1 uses [global ...] for every model, else each has its own below [model NAME]\n";
    for (const auto & [name, keys] : all) {
        res += name.empty() ? "\n" : "\n[" + name + "]\n"; // "" sorts first
        for (const auto & [key, value] : keys) { res += key + " = " + value + "\n"; }
    }
    return res;
}

// what the page sent, into the sections; throws and changes nothing when it does not fit into such a file
inline void settings_change(settings_sections & all, const common_json & sent) {
    const auto plain = [](const std::string & s, size_t most, const char * without) {
        for (const unsigned char c : s) { if (c < 32 || c == 127) { return false; } }
        return !s.empty() && s.size() <= most && s.find_first_of(without) == std::string::npos && s.front() != ' ' && s.back() != ' ';
    };
    if (!sent.is_object()) { throw std::invalid_argument("settings are sections with keys"); }
    settings_sections res = all;
    for (const auto & [name, keys] : sent.items()) {
        const std::string kind = name.substr(0, name.find(' '));
        if (!plain(name, 120, "[]") || (kind != "global" && kind != "model" && kind != "profile" && name != "folders")) { throw std::invalid_argument("no section for settings: " + name); }
        res.erase(name);
        if (keys.is_null()) { continue; }
        if (!keys.is_object()) { throw std::invalid_argument(name + " holds no keys"); }
        for (const auto & [key, value] : keys.items()) {
            const std::string said = value.is_string() ? value.template get<std::string>() : value.dump();
            if (!plain(key, 40, "=[];#") || !plain(said, name == "folders" ? 4000 : 200, "")) { throw std::invalid_argument("no setting: " + key); }
            res[name][key] = said;
        }
        if (res.size() > 2000) { throw std::invalid_argument("too many sections"); }
    }
    all = res;
}

// what: null only reads. The file is replaced at once, so a stop in the middle leaves the old one
inline settings_sections settings_file(const std::string & path, const common_json & what) {
    static std::mutex one;
    std::lock_guard<std::mutex> lock(one);
    const auto file = std::filesystem::u8path(path);
    std::ostringstream text;
    { std::ifstream in(file, std::ios::binary); if (in) { text << in.rdbuf(); } }
    settings_sections all = settings_read(text.str());
    if (what.is_null()) { return all; }
    settings_change(all, what);
    const auto next = std::filesystem::u8path(path + ".new");
    {
        std::ofstream out(next, std::ios::binary);
        out << settings_text(all);
        out.close();
        if (!out) { throw std::runtime_error("cannot write " + path); }
    }
    std::filesystem::rename(next, file);
    return all;
}

inline bool settings_downloads_all(const settings_sections & all) {
    const auto it = all.find("");
    return it != all.end() && it->second.count("enabledl") && it->second.at("enabledl") == "1";
}

inline std::string settings_folders(const settings_sections & all) {
    const auto it = all.find("folders");
    return it == all.end() || !it->second.count("models") ? std::string() : it->second.at("models");
}
