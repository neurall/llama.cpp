#pragma once

// fork: -dl URL [NAME] in a line of a terminal: the file is fetched into this folder before the models of the line start, and they find it by its name

#include "cli-commands-fork.h"

#include <filesystem>
#include <map>

struct cli_download {
    std::string url, name; // name "": as the address calls it
    size_t      file = std::string::npos; // the word of the line that waits for the file's name: the command behind it has no file and no text of its own
};

inline bool cli_is_url(const std::string & s) { return s.rfind("http://", 0) == 0 || s.rfind("https://", 0) == 0; }

// takes them out of the line
inline std::vector<cli_download> cli_downloads_of(std::vector<std::string> & args, std::string & why) {
    std::vector<cli_download> res;
    std::vector<std::string> rest;
    size_t from = 0; // the first of those that stand in front of the same command
    for (size_t i = 0; i < args.size(); i++) {
        if (i > 0 && (args[i] == "-dl" || args[i] == "--dl")) {
            cli_download one;
            if (i + 1 >= args.size() || args[i + 1].empty() || args[i + 1][0] == '-') { why = "-dl needs an address"; return {}; }
            one.url = args[++i];
            if (i + 1 < args.size() && !args[i + 1].empty() && args[i + 1][0] != '-') { one.name = args[++i]; }
            res.push_back(one);
            continue;
        }
        if (from < res.size() && (args[i] == "-m" || args[i] == "--model") && i + 1 < args.size()) {
            std::vector<std::string> command = { "" };
            for (size_t k = i; k < args.size() && args[k] != "-dl" && args[k] != "--dl" && (k == i || (args[k] != "-m" && args[k] != "--model")); k++) { command.push_back(args[k]); }
            command = cli_bare_prompts(command);
            const bool own = std::any_of(command.begin(), command.end(), [](const std::string & w) { return w == "-p" || w == "--prompt" || w == "--audio" || w == "--video" || chat_short_option(w) == "--image"; });
            for (; from < res.size(); from++) { if (!own) { rest.push_back("-img"); res[from].file = rest.size(); rest.push_back(""); } }
        }
        rest.push_back(args[i]);
    }
    args = rest;
    return res;
}

// what the address calls the file, without a folder and without signs that a drive does not take
inline std::string cli_url_file(const std::string & url) {
    std::string path = url.substr(0, url.find_first_of("?#"));
    const size_t host = path.find("://"), slash = path.find_last_of('/');
    std::string res;
    if (slash != std::string::npos && slash > host + 2) {
        for (size_t i = slash + 1; i < path.size(); i++) {
            unsigned code = 0;
            char c = path[i];
            if (c == '%' && i + 2 < path.size() && sscanf(path.substr(i + 1, 2).c_str(), "%2x", &code) == 1) { c = (char) code; i += 2; }
            res += (unsigned char) c < 32 || std::strchr("/\\:*?\"<>|", c) ? '_' : c;
        }
    }
    res.erase(0, res.find_first_not_of(". -"));
    return res.empty() ? "download" : res;
}

// "" for a page and for what is not known
inline std::string cli_type_ending(const std::string & type) {
    static const std::map<std::string, std::string> endings = {
        { "image/png", ".png" }, { "image/jpeg", ".jpg" }, { "image/webp", ".webp" }, { "image/gif", ".gif" }, { "image/bmp", ".bmp" },
        { "video/mp4", ".mp4" }, { "video/webm", ".webm" }, { "video/quicktime", ".mov" }, { "video/x-matroska", ".mkv" },
        { "audio/mpeg", ".mp3" }, { "audio/wav", ".wav" }, { "audio/x-wav", ".wav" }, { "audio/flac", ".flac" }, { "audio/ogg", ".ogg" }, { "audio/mp4", ".m4a" },
        { "model/gltf-binary", ".glb" },
    };
    std::string only = string_strip(type.substr(0, type.find(';')));
    std::transform(only.begin(), only.end(), only.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    const auto it = endings.find(only);
    return it == endings.end() ? "" : it->second;
}

// the ending: the one that was said, else the one of the address, else what the server says it is
inline std::string cli_download_name(const std::string & url, const std::string & name, const std::string & type) {
    const std::string file = cli_url_file(url), ending = std::filesystem::u8path(file).extension().u8string();
    std::string res = name.empty() ? file : name;
    if (!std::filesystem::u8path(res).has_extension()) { res += ending.empty() ? cli_type_ending(type) : ending; }
    return res;
}

// fetches all of them and puts their names into the line. false: one of them failed, it was said why
bool cli_downloads(std::vector<std::string> & args, std::vector<std::string> & files);
