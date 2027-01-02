#pragma once

// fork: -dl ADDRESS [NAME], for a clip -dlv, in a line of a terminal: the file is fetched into this folder before the models of the line start, and they find it by its name

#include "cli-commands-fork.h"

#include <filesystem>
#include <map>

struct cli_download {
    std::string url, name; // name "": as the address calls it
    bool        clip = false; // -dlv
    size_t      file = std::string::npos; // the word of the line that waits for the file's name: the command behind it has no file and no text of its own
};

inline bool cli_is_download(const std::string & s) { return s == "-dl" || s == "--dl" || s == "-dlv" || s == "--dlv"; }
inline bool cli_is_url(const std::string & s) { return s.rfind("http://", 0) == 0 || s.rfind("https://", 0) == 0; }

// takes them out of the line
inline std::vector<cli_download> cli_downloads_of(std::vector<std::string> & args, std::string & why) {
    std::vector<cli_download> res;
    std::vector<std::string> rest;
    size_t from = 0; // the first of those that stand in front of the same command
    for (size_t i = 0; i < args.size(); i++) {
        if (i > 0 && cli_is_download(args[i])) {
            cli_download one;
            if (i + 1 >= args.size() || args[i + 1].empty() || args[i + 1][0] == '-') { why = args[i] + " needs an address"; return {}; }
            one.clip = args[i].back() == 'v';
            one.url = args[++i];
            if (i + 1 < args.size() && !args[i + 1].empty() && args[i + 1][0] != '-') { one.name = args[++i]; }
            res.push_back(one);
            continue;
        }
        if (from < res.size() && (args[i] == "-m" || args[i] == "--model") && i + 1 < args.size()) {
            std::vector<std::string> command = { "" };
            for (size_t k = i; k < args.size() && !cli_is_download(args[k]) && (k == i || (args[k] != "-m" && args[k] != "--model")); k++) { command.push_back(args[k]); }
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

// the ending: the one that was said, else the one of the address. "": none is known
inline std::string cli_download_name(const std::string & url, const std::string & name) {
    const std::string file = cli_url_file(cli_is_url(url) ? url : "x://x/" + url);
    return name.empty() ? file : std::filesystem::u8path(name).has_extension() ? name : name + std::filesystem::u8path(file).extension().u8string();
}

// of curl and wget the first that is in one of the folders of PATH, with what it needs to follow an address and to fail on an error. "": neither
inline std::string cli_fetcher(const std::string & path) {
#ifdef _WIN32
    const char between = ';', * ending = ".exe";
#else
    const char between = ':', * ending = "";
#endif
    for (const auto & [name, options] : { std::pair<std::string, std::string> { "curl", " -fsSL" }, { "wget", " -nv" } }) {
        std::istringstream folders(path);
        std::error_code ec;
        for (std::string folder; std::getline(folders, folder, between);) {
            if (!folder.empty() && std::filesystem::is_regular_file(std::filesystem::u8path(folder) / (name + ending), ec)) { return name + options; }
        }
    }
    return "";
}

// fetches all of them and puts their names into the line. false: one of them failed, it was said why
bool cli_downloads(std::vector<std::string> & args, std::vector<std::string> & files);
